# stlcost: estimate a 3D print from an STL

![tests](https://github.com/tunassahin/stl-print-cost/actions/workflows/tests.yml/badge.svg)

A command-line tool that estimates an FDM print before you open a slicer. You give it an STL and it gives back volume, filament mass, a rough print time and a cost, usually in under a second, for any number of copies. There is a [browser version](https://tunasahin.com/projects/stl-print-cost/) too.

```text
$ python stlcost.py examples/calibration_cube_20mm.stl --copies 10
part        : calibration_cube_20mm.stl  (20.0 x 20.0 x 20.0 mm)
volume      : 8.00 cm^3   area: 24.0 cm^2
filament    : 39.04 cm^3  ->  48.4 g PLA  (x10)
print time  : ~3.6 h (rough)
cost        : material 0.97 + machine 1.81
price       : 3.61  (markup 30%)
```

## How it works

1. It reads the STL, binary or ASCII, and detects which one from the file layout. STL has no unit, so the numbers are taken as millimetres.
2. It splits the mesh into separate parts. A shell that faces the other way and sits inside a part is a hollow in it.
3. The volume comes from the divergence theorem (sum of signed tetrahedra from each facet to a point on the part), the surface area from facet cross products.
4. The filament model, for each part:
   - shell volume = surface area × wall thickness *(capped at the part volume for thin parts)*
   - filament volume = shell + infill × (volume − shell)
   - mass = filament volume × material density (PLA, PETG, ABS, ASA, TPU, Nylon)
5. The print time comes from one volumetric rate, and the price is `(material + machine time) × (1 + markup)`. A markup of 30% on the cost is a margin of 23% on the price.

The time is rough on purpose. Calibrate the rate once against your own slicer, as below.

It warns you when the mesh isn't watertight or some faces point the wrong way, because the volume can then be far off. It warns you too when faces lie on top of each other, as when a part is in the file twice. It also says when there is more than one part in the file: parts that overlap are not merged, so the volume they share counts twice.

## Usage

```bash
pip install numpy
python stlcost.py part.stl --material PETG --infill 0.3 --price 25 --copies 4
python stlcost.py -h        # all options: wall, rate, machine cost/h, markup
```

```python
import stlcost
q = stlcost.quote(stlcost.read_stl("part.stl"), material="PLA", infill=0.2)
print(q.mass_g, q.price, q.warnings)
```

### Calibrating print time

Slice one typical part in your slicer, note the filament volume and the time, and set `--rate` = filament mm³ / seconds. The default (3 mm³/s) is a middle value for a 0.4 mm nozzle at normal quality.

## Tests

```bash
pip install numpy pytest
pytest
```

Tests cover exact box volumes and areas, parts far from the origin, hollows and parts written inside out, meshes with a missing or turned triangle, ASCII/binary round trips, damaged files, solid vs. thin-shell parts, and price scaling with copies and markup. They run on every push via GitHub Actions.

## Roadmap

- Support material estimate from overhang area
- Batch mode: quote a whole folder into a CSV

## License

MIT
