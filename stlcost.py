"""
stlcost - quote a 3D print straight from an STL file.

Reads ASCII or binary STL, computes the mesh volume, surface area and
bounding box, then estimates filament usage, print time and price.

    python stlcost.py part.stl
    python stlcost.py part.stl --material PETG --infill 0.3 --price 25 --copies 4

STL has no unit, so the numbers are read as millimetres.

Estimation model (FDM), for each separate part in the file:
    shell volume  = surface area x wall thickness   (capped at the part volume)
    filament vol. = shell + infill_fraction x (part volume - shell)
    mass          = filament volume x material density
    print time    = filament volume / effective volumetric rate  (rough)
    price         = (material cost + machine time cost) x (1 + markup)
"""

from __future__ import annotations

import argparse
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# density in g/cm^3
MATERIALS = {"PLA": 1.24, "PETG": 1.27, "ABS": 1.04, "ASA": 1.07, "TPU": 1.21,
             "NYLON": 1.14}


NUMBER = re.compile(r"[+-]?(([0-9]+\.?[0-9]*|\.[0-9]+)(e[+-]?[0-9]+)?|nan|inf(inity)?)", re.I)
MAX_MM = 1e6                 # 1 km; a larger or undefined coordinate means a damaged file


def read_stl(path: str | Path) -> np.ndarray:
    """Return triangles as an (n, 3, 3) float array (mm). Handles ASCII and binary."""
    tris = _triangles(path)
    if not (np.abs(tris) <= MAX_MM).all():               # also true for nan
        raise ValueError(f"{path}: the file is damaged, a coordinate is not a usable number")
    return tris


def _triangles(path: str | Path) -> np.ndarray:
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        # An ASCII file read as binary gives an absurd n, so the size tells the two
        # apart. Some exporters pad the end of a binary file with a few bytes.
        if n > 0 and 0 <= len(data) - (84 + 50 * n) < 50:
            rec = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            return np.frombuffer(data, dtype=rec, count=n, offset=84)["v"].astype(float)
    # A byte that isn't text becomes U+FFFD: harmless in a name, but it spoils a number.
    text = data.decode("utf-8-sig", errors="replace").strip()
    lines = [w for line in re.split(r"\r\n|\r|\n", text) if (w := line.split())]
    verts = [w[1:] for w in lines if w[0].lower() == "vertex"]
    if (not text.lower().startswith("solid") or not verts
            or len(verts) != 3 * sum(w[0].lower() == "facet" for w in lines)
            or any(len(v) != 3 or not all(map(NUMBER.fullmatch, v)) for v in verts)):
        raise ValueError(f"{path}: not a valid STL file")
    return np.asarray(verts, dtype=float).reshape(-1, 3, 3)


def write_ascii_stl(path: str | Path, tris: np.ndarray, name: str = "part") -> None:
    lines = [f"solid {name}"]
    for t in tris:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        n = n / (np.linalg.norm(n) or 1.0)
        lines += [f"  facet normal {n[0]:.6g} {n[1]:.6g} {n[2]:.6g}", "    outer loop"]
        lines += [f"      vertex {float(v[0])!r} {float(v[1])!r} {float(v[2])!r}" for v in t]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    Path(path).write_text("\n".join(lines) + "\n")


def write_binary_stl(path: str | Path, tris: np.ndarray) -> None:
    out = bytearray(b"binary stl".ljust(80, b"\0"))
    out += struct.pack("<I", len(tris))
    for t in tris:
        out += struct.pack("<3f", 0, 0, 0) + struct.pack("<9f", *t.ravel()) + b"\0\0"
    Path(path).write_bytes(bytes(out))


def _signed_volume(tris: np.ndarray, origin: np.ndarray) -> float:
    """Sum of the signed tetrahedra from each triangle to `origin`, which is best near the part."""
    t = tris - origin
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6.0


def _join(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number the groups that n things fall into when a[k] and b[k] belong together."""
    root = np.arange(n)
    while True:
        ra, rb = root[a], root[b]
        if (ra == rb).all():
            return np.unique(root, return_inverse=True)[1]
        np.minimum.at(root, np.maximum(ra, rb), np.minimum(ra, rb))
        while (root[root] != root).any():
            root = root[root]


def _shells(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """For each triangle the number of its shell (-1 for one too thin to matter), for each shell
    whether it is closed, and whether more than two triangles of a shell meet at an edge.

    Triangles belong together when they share an edge. Two parts that touch at a corner or along
    an edge stay two. Closed means that every edge is used as often one way as the other.
    """
    pts = tris.reshape(-1, 3)
    lo = pts.min(axis=0)
    # Corners closer than a ten-millionth of the size are one corner: exporters leave round-off.
    grid = np.floor((pts - lo) / ((pts - lo).max() or 1.0) * 1e7 + 0.5).astype(np.int64)
    _, xy = np.unique(grid[:, 0] * 2**25 + grid[:, 1], return_inverse=True)
    _, idx = np.unique(xy.astype(np.int64) * 2**25 + grid[:, 2], return_inverse=True)
    idx = idx.reshape(-1, 3)
    shell = np.full(len(tris), -1)
    good = np.flatnonzero((idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 2] != idx[:, 0]))
    if not len(good):
        return shell, np.zeros(0, dtype=bool), False
    idx = idx[good]
    u, v = idx.ravel(), idx[:, [1, 2, 0]].ravel()
    tri = np.repeat(np.arange(len(good)), 3)
    _, edge, uses = np.unique(np.minimum(u, v).astype(np.int64) * (int(idx.max()) + 1) + np.maximum(u, v),
                              return_inverse=True, return_counts=True)
    order = np.argsort(edge, kind="stable")
    pair = order[uses[edge[order]] == 2].reshape(-1, 2)
    part = _join(len(good), tri[pair[:, 0]], tri[pair[:, 1]])

    def balance(part):
        n = int(part.max()) + 1
        key, k, count = np.unique(edge.astype(np.int64) * n + part[tri], return_inverse=True, return_counts=True)
        net = np.bincount(k, weights=np.sign(v - u), minlength=len(key))
        closed = np.ones(n, dtype=bool)
        closed[(key % n)[net != 0]] = False
        return closed, bool((count > 2).any())

    closed, crowded = balance(part)
    # Where more than two triangles meet at an edge, pieces that aren't closed alone go together.
    many = order[(uses[edge[order]] > 2) & ~closed[part[tri[order]]]]
    if len(many) > 1:
        same = np.flatnonzero(edge[many][1:] == edge[many][:-1])
        part = _join(int(part.max()) + 1, part[tri[many[same]]], part[tri[many[same + 1]]])[part]
        closed, crowded = balance(part)
    shell[good] = part
    return shell, closed, crowded


class _Solid:
    """A closed shell, and whether a point is inside it."""

    def __init__(self, tris: np.ndarray):
        self.tris, self.volume = tris, _signed_volume(tris, tris[0, 0])
        self.lo, self.hi = tris.min(axis=(0, 1)), tris.max(axis=(0, 1))
        self.point = np.array([0.5127, 0.2931, 0.1942]) @ tris[0]        # on its surface, off the edges
        self.box = None

    def holds(self, point: np.ndarray) -> bool:
        """Follow a vertical line up from the point and count the faces it goes in and out of."""
        if self.box is None:
            lo, hi = self.tris.min(axis=1), self.tris.max(axis=1)
            self.box = lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1], hi[:, 2]
        x0, x1, y0, y1, z1 = self.box
        t = self.tris[(x0 <= point[0]) & (x1 >= point[0]) & (y0 <= point[1]) & (y1 >= point[1]) & (z1 >= point[2])] - point
        x, y, z = t[:, :, 0], t[:, :, 1], t[:, :, 2]
        c = x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y      # areas opposite corners 2, 0, 1
        hit = (c > 0).all(axis=1) | (c < 0).all(axis=1)
        c, z = c[hit], z[hit]
        area = c.sum(axis=1)
        height = (c[:, 1] * z[:, 0] + c[:, 2] * z[:, 1] + c[:, 0] * z[:, 2]) / area
        return bool(np.sign(area[height > 0]).sum() != 0)


def parts(tris: np.ndarray) -> tuple[list[tuple[float, float]], list[str]]:
    """(volume, area) of every separate part, and what is wrong with the mesh, if anything.

    A shell that faces the other way and sits inside a part is a hollow in it. One that faces
    the other way but stands on its own is a part whose triangles were written inside out.
    Triangles of shells that aren't closed are summed together, as well as that can be done.
    """
    tris = np.asarray(tris, dtype=float)
    if not len(tris):
        return [], []
    shell, closed, crowded = _shells(tris)
    order = np.argsort(shell, kind="stable")[(shell < 0).sum():]
    groups = np.split(tris[order], np.cumsum(np.bincount(shell[order]))[:-1]) if len(order) else []
    out, notes = [], []
    if not closed.all():
        notes.append("the mesh isn't watertight or some faces point the wrong way, so the volume can be far off")
        loose = np.concatenate([g for g, ok in zip(groups, closed) if not ok])
        pts = loose.reshape(-1, 3)
        out.append([abs(_signed_volume(loose, (pts.min(axis=0) + pts.max(axis=0)) / 2)), surface_area(loose)])
    if crowded:
        notes.append("more than two triangles meet at an edge, so some faces may lie on top of each other and count twice")
    solid = sorted((_Solid(g) for g, ok in zip(groups, closed) if ok), key=lambda s: -abs(s.volume))
    mixed = bool(solid) and min(s.volume for s in solid) < 0 < max(s.volume for s in solid)
    if mixed:
        lo, hi = np.array([s.lo for s in solid]), np.array([s.hi for s in solid])
    own = []                                         # the part a shell is, or None for a hollow
    for i, s in enumerate(solid):
        around = None
        if mixed:                                    # the smallest shell around this one
            for j in np.flatnonzero((lo[:i] <= s.lo).all(axis=1) & (hi[:i] >= s.hi).all(axis=1))[::-1]:
                if solid[j].holds(s.point):
                    around = j
                    break
        if around is not None and own[around] and s.volume * solid[around].volume < 0:
            own[around][0] -= abs(s.volume)
            own[around][1] += surface_area(s.tris)
            own.append(None)
        else:
            own.append([abs(s.volume), surface_area(s.tris)])
            out.append(own[-1])
    return [(max(v, 0.0), float(a)) for v, a in out], notes


def volume(tris: np.ndarray) -> float:
    """Enclosed volume (mm^3) of all parts together, wherever they sit in space."""
    return math.fsum(v for v, _ in parts(tris)[0])


def surface_area(tris: np.ndarray) -> float:
    tris = np.asarray(tris, dtype=float)
    return 0.5 * float(np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0],
                                               tris[:, 2] - tris[:, 0]), axis=1).sum())


def bounding_box(tris: np.ndarray) -> np.ndarray:
    pts = np.asarray(tris, dtype=float).reshape(-1, 3)
    return pts.max(axis=0) - pts.min(axis=0)


def box_mesh(a: float, b: float, c: float) -> np.ndarray:
    """Closed, outward-oriented box a x b x c (useful for tests and calibration)."""
    v = np.array([[0, 0, 0], [a, 0, 0], [a, b, 0], [0, b, 0],
                  [0, 0, c], [a, 0, c], [a, b, c], [0, b, c]], dtype=float)
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return v[np.array(f)]


@dataclass
class Quote:
    volume_mm3: float
    area_mm2: float
    bbox_mm: tuple
    filament_cm3: float
    mass_g: float
    hours: float
    material_cost: float
    machine_cost: float
    price: float
    parts: int = 1
    warnings: tuple = ()


def quote(tris: np.ndarray, material: str = "PLA", infill: float = 0.2,
          wall: float = 1.2, price_per_kg: float = 20.0,
          rate_mm3_s: float = 3.0, machine_per_hour: float = 0.5,
          margin: float = 0.3, copies: int = 1) -> Quote:
    """Estimate filament, time and price for `copies` prints of a mesh.

    `margin` is a markup on the cost: 0.3 turns a cost of 10 into a price of 13.
    """
    if not all(map(math.isfinite, (infill, wall, price_per_kg, rate_mm3_s, machine_per_hour, margin, copies))):
        raise ValueError("every setting must be an ordinary number")
    if not 0.0 <= infill <= 1.0:
        raise ValueError("infill must be between 0 and 1")
    if copies < 1 or copies != int(copies):
        raise ValueError("copies must be a whole number, at least 1")
    if wall < 0 or rate_mm3_s <= 0:
        raise ValueError("wall can't be negative and rate must be positive")
    if price_per_kg < 0 or machine_per_hour < 0 or margin < -1:
        raise ValueError("price and machine cost can't be negative, and markup not below -1")
    density = MATERIALS[material.upper()]
    bodies, notes = parts(tris)
    v, a = math.fsum(b[0] for b in bodies), math.fsum(b[1] for b in bodies)
    if v <= 1e-12 * a**1.5:                          # nothing, or nothing but round-off
        raise ValueError("this mesh has no volume")
    # The cap is per part: what a thin plate can't take as wall isn't wall in the part next to it.
    shell = math.fsum(min(area * wall, vol) for vol, area in bodies)
    fil_mm3 = (shell + infill * (v - shell)) * copies
    mass = fil_mm3 / 1000.0 * density
    hours = fil_mm3 / rate_mm3_s / 3600.0
    mat_cost = mass / 1000.0 * price_per_kg
    mach_cost = hours * machine_per_hour
    if not math.isfinite((mat_cost + mach_cost) * (1.0 + margin)):
        raise ValueError("these settings give a time or a price that is too large to be real")
    if len(bodies) > 1:
        notes.append(f"{len(bodies)} separate parts; if they overlap, the shared volume counts twice")
    return Quote(v, a, tuple(np.round(bounding_box(tris), 2)), fil_mm3 / 1000.0,
                 mass, hours, mat_cost, mach_cost,
                 (mat_cost + mach_cost) * (1.0 + margin), len(bodies), tuple(notes))


def main() -> None:
    ap = argparse.ArgumentParser(description="Quote a 3D print from an STL file.")
    ap.add_argument("stl")
    ap.add_argument("--material", default="PLA", choices=sorted(MATERIALS))
    ap.add_argument("--infill", type=float, default=0.2, help="0-1, default 0.2")
    ap.add_argument("--wall", type=float, default=1.2, help="shell thickness, mm")
    ap.add_argument("--price", type=float, default=20.0, help="filament price per kg")
    ap.add_argument("--rate", type=float, default=3.0, help="effective mm^3/s")
    ap.add_argument("--machine", type=float, default=0.5, help="machine cost per hour")
    ap.add_argument("--markup", "--margin", dest="margin", type=float, default=0.3,
                    help="added to the cost, 0.3 = 30%% (a 23%% margin on the price)")
    ap.add_argument("--copies", type=int, default=1)
    a = ap.parse_args()

    try:
        q = quote(read_stl(a.stl), a.material, a.infill, a.wall, a.price, a.rate,
                  a.machine, a.margin, a.copies)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    x, y, z = q.bbox_mm
    print(f"part        : {Path(a.stl).name}  ({x} x {y} x {z} mm)")
    print(f"volume      : {q.volume_mm3 / 1000:.2f} cm^3   area: {q.area_mm2 / 100:.1f} cm^2")
    print(f"filament    : {q.filament_cm3:.2f} cm^3  ->  {q.mass_g:.1f} g {a.material}"
          f"  (x{a.copies})")
    print(f"print time  : ~{q.hours:.1f} h (rough)")
    print(f"cost        : material {q.material_cost:.2f} + machine {q.machine_cost:.2f}")
    print(f"price       : {q.price:.2f}  (markup {a.margin:.0%})")
    for note in q.warnings:
        print(f"note        : {note}")


if __name__ == "__main__":
    main()
