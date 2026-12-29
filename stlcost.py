"""
stlcost - quote a 3D print straight from an STL file.

Reads ASCII or binary STL, computes the mesh volume, surface area and
bounding box, then estimates filament usage, print time and price.

    python stlcost.py part.stl
    python stlcost.py part.stl --material PETG --infill 0.3 --price 25 --copies 4

Estimation model (FDM):
    shell volume  = surface area x wall thickness   (capped at the part volume)
    filament vol. = shell + infill_fraction x (part volume - shell)
    mass          = filament volume x material density
    print time    = filament volume / effective volumetric rate  (rough)
    price         = (material cost + machine time cost) x (1 + margin)
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# density in g/cm^3
MATERIALS = {"PLA": 1.24, "PETG": 1.27, "ABS": 1.04, "ASA": 1.07, "TPU": 1.21,
             "NYLON": 1.14}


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
    try:
        verts = [list(map(float, line.split()[1:4]))
                 for line in data.decode("utf-8", errors="ignore").splitlines()
                 if line.strip().lower().startswith("vertex")]
    except ValueError:
        verts = []
    if not verts or len(verts) % 3 or any(len(v) != 3 for v in verts):
        raise ValueError(f"{path}: not a valid STL file")
    return np.asarray(verts, dtype=float).reshape(-1, 3, 3)


def write_ascii_stl(path: str | Path, tris: np.ndarray, name: str = "part") -> None:
    lines = [f"solid {name}"]
    for t in tris:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        n = n / (np.linalg.norm(n) or 1.0)
        lines += [f"  facet normal {n[0]:.6g} {n[1]:.6g} {n[2]:.6g}", "    outer loop"]
        lines += [f"      vertex {v[0]:.6g} {v[1]:.6g} {v[2]:.6g}" for v in t]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    Path(path).write_text("\n".join(lines) + "\n")


def write_binary_stl(path: str | Path, tris: np.ndarray) -> None:
    out = bytearray(b"binary stl".ljust(80, b"\0"))
    out += struct.pack("<I", len(tris))
    for t in tris:
        out += struct.pack("<3f", 0, 0, 0) + struct.pack("<9f", *t.ravel()) + b"\0\0"
    Path(path).write_bytes(bytes(out))


def volume(tris: np.ndarray) -> float:
    """Enclosed volume (mm^3) of a closed, consistently oriented mesh."""
    if len(tris) == 0:
        return 0.0
    # Any common origin works for a closed surface. Use a vertex to avoid
    # cancellation between large terms when the part is far from (0, 0, 0).
    local = np.subtract(tris, tris[0, 0], dtype=np.float64)
    cross = np.cross(local[:, 1], local[:, 2])
    return abs(np.einsum("ij,ij->i", local[:, 0], cross).sum()) / 6.0


def surface_area(tris: np.ndarray) -> float:
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0],
                                         tris[:, 2] - tris[:, 0]), axis=1).sum()


def bounding_box(tris: np.ndarray) -> np.ndarray:
    pts = tris.reshape(-1, 3)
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


def quote(tris: np.ndarray, material: str = "PLA", infill: float = 0.2,
          wall: float = 1.2, price_per_kg: float = 20.0,
          rate_mm3_s: float = 3.0, machine_per_hour: float = 0.5,
          margin: float = 0.3, copies: int = 1) -> Quote:
    """Estimate filament, time and price for `copies` prints of a mesh."""
    if not 0.0 <= infill <= 1.0:
        raise ValueError("infill must be between 0 and 1")
    if copies < 1 or wall < 0 or rate_mm3_s <= 0:
        raise ValueError("copies must be at least 1, wall not negative and rate positive")
    density = MATERIALS[material.upper()]
    v = volume(tris)
    a = surface_area(tris)
    shell = min(a * wall, v)
    fil_mm3 = (shell + infill * (v - shell)) * copies
    mass = fil_mm3 / 1000.0 * density
    hours = fil_mm3 / rate_mm3_s / 3600.0
    mat_cost = mass / 1000.0 * price_per_kg
    mach_cost = hours * machine_per_hour
    return Quote(v, a, tuple(np.round(bounding_box(tris), 2)), fil_mm3 / 1000.0,
                 mass, hours, mat_cost, mach_cost,
                 (mat_cost + mach_cost) * (1.0 + margin))


def main() -> None:
    ap = argparse.ArgumentParser(description="Quote a 3D print from an STL file.")
    ap.add_argument("stl")
    ap.add_argument("--material", default="PLA", choices=sorted(MATERIALS))
    ap.add_argument("--infill", type=float, default=0.2, help="0-1, default 0.2")
    ap.add_argument("--wall", type=float, default=1.2, help="shell thickness, mm")
    ap.add_argument("--price", type=float, default=20.0, help="filament price per kg")
    ap.add_argument("--rate", type=float, default=3.0, help="effective mm^3/s")
    ap.add_argument("--machine", type=float, default=0.5, help="machine cost per hour")
    ap.add_argument("--margin", type=float, default=0.3, help="profit margin, 0.3 = 30%%")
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
    print(f"price       : {q.price:.2f}  (margin {a.margin:.0%})")


if __name__ == "__main__":
    main()
