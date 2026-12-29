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
    lines = [line.split() for line in re.split(r"\r\n|\r|\n", text)]
    verts = [w[1:] for w in lines if w and w[0].lower() == "vertex"]
    if (not text.lower().startswith("solid") or not verts or len(verts) % 3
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


def _shells(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each triangle the number of its shell (triangles joined by corners), and for each
    shell whether it is closed: every edge is used as often one way as the other."""
    pts = tris.reshape(-1, 3)
    lo = pts.min(axis=0)
    # Corners closer than a ten-millionth of the size are one corner: exporters leave round-off.
    grid = np.floor((pts - lo) / ((pts - lo).max() or 1.0) * 1e7 + 0.5).astype(np.int64)
    _, xy = np.unique(grid[:, 0] * 2**25 + grid[:, 1], return_inverse=True)
    _, idx = np.unique(xy.astype(np.int64) * 2**25 + grid[:, 2], return_inverse=True)
    idx = idx.reshape(-1, 3)
    n = int(idx.max()) + 1
    root = np.arange(n)
    a, b = np.concatenate([idx[:, 0], idx[:, 1]]), np.concatenate([idx[:, 1], idx[:, 2]])
    while True:
        ra, rb = root[a], root[b]
        if (ra == rb).all():
            break
        np.minimum.at(root, np.maximum(ra, rb), np.minimum(ra, rb))
        while (root[root] != root).any():
            root = root[root]
    _, shell = np.unique(root[idx[:, 0]], return_inverse=True)

    u, v = idx.ravel(), idx[:, [1, 2, 0]].ravel()
    keys, edge = np.unique(np.minimum(u, v).astype(np.int64) * n + np.maximum(u, v), return_inverse=True)
    net = np.bincount(edge, weights=np.sign(v - u), minlength=len(keys))
    closed = np.ones(shell.max() + 1, dtype=bool)
    closed[np.repeat(shell, 3)[net[edge] != 0]] = False
    return shell, closed


def _inside(point: np.ndarray, tris: np.ndarray) -> bool:
    """Is the point inside this closed shell? From the solid angle the shell fills around it."""
    a, b, c = (tris[:, k] - point for k in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    dot = lambda p, q: np.einsum("ij,ij->i", p, q)                       # noqa: E731
    angle = 2 * np.arctan2(dot(a, np.cross(b, c)),
                           la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb)
    return abs(angle.sum()) > 2 * math.pi


def parts(tris: np.ndarray) -> tuple[list[tuple[float, float]], bool]:
    """(volume, area) of every separate part, and whether the whole mesh is watertight.

    A shell that faces the other way and sits inside a part is a hollow in it. One that faces
    the other way but stands on its own is a part whose triangles were written inside out.
    Triangles of shells that aren't closed are summed together, as well as that can be done.
    """
    tris = np.asarray(tris, dtype=float)
    shell, closed = _shells(tris)
    order = np.argsort(shell, kind="stable")
    groups = np.split(tris[order], np.cumsum(np.bincount(shell))[:-1])
    out, solid = [], []
    if not closed.all():
        loose = np.concatenate([g for g, ok in zip(groups, closed) if not ok])
        pts = loose.reshape(-1, 3)
        out.append([abs(_signed_volume(loose, (pts.min(axis=0) + pts.max(axis=0)) / 2)), surface_area(loose)])
    for g, ok in zip(groups, closed):
        if ok:
            solid.append((_signed_volume(g, g[0, 0]), g))
    solid.sort(key=lambda s: -abs(s[0]))
    if solid and min(s[0] for s in solid) < 0 < max(s[0] for s in solid):
        lo = np.array([g.min(axis=(0, 1)) for _, g in solid])
        hi = np.array([g.max(axis=(0, 1)) for _, g in solid])
        size = np.array([len(g) for _, g in solid])
        owner = [-1] * len(solid)                    # the part a shell is a hollow of, or -1
        work = 0
        for i, (v, g) in enumerate(solid):
            for j in np.flatnonzero((lo[:i] <= lo[i]).all(axis=1) & (hi[:i] >= hi[i]).all(axis=1))[::-1]:
                work += size[j]                      # with thousands of hollows the box has to do
                if work > 2e7 or _inside(g[0, 0], solid[j][1]):
                    if owner[j] < 0 and v * solid[j][0] < 0:
                        owner[i] = int(j)
                    break
    else:
        owner = [-1] * len(solid)
    at = {}
    for i, (v, g) in enumerate(solid):
        if owner[i] < 0:
            at[i] = len(out)
            out.append([abs(v), surface_area(g)])
        else:
            out[at[owner[i]]][0] -= abs(v)
            out[at[owner[i]]][1] += surface_area(g)
    return [(max(v, 0.0), float(a)) for v, a in out], bool(closed.all())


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
    bodies, watertight = parts(tris)
    v, a = math.fsum(b[0] for b in bodies), math.fsum(b[1] for b in bodies)
    if v <= 0:
        raise ValueError("this mesh has no volume")
    # The cap is per part: what a thin plate can't take as wall isn't wall in the part next to it.
    shell = math.fsum(min(area * wall, vol) for vol, area in bodies)
    fil_mm3 = (shell + infill * (v - shell)) * copies
    mass = fil_mm3 / 1000.0 * density
    hours = fil_mm3 / rate_mm3_s / 3600.0
    mat_cost = mass / 1000.0 * price_per_kg
    mach_cost = hours * machine_per_hour
    notes = []
    if not watertight:
        notes.append("the mesh isn't watertight or some faces point the wrong way, so the volume can be far off")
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
