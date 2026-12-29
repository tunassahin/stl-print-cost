# stlcost: estimate a 3D print from an STL

![tests](https://github.com/tunassahin/stl-print-cost/actions/workflows/tests.yml/badge.svg)

A command-line tool that estimates an FDM print before you open a slicer. You give it an STL and it gives back volume, filament mass, a rough print time and a cost, in under a second, for any number of copies. There is a [browser version](https://tunasahin.com/projects/stl-print-cost/) too.

```text
$ python stlcost.py examples/calibration_cube_20mm.stl --copies 10
part        : calibration_cube_20mm.stl  (20.0 x 20.0 x 20.0 mm)
volume      : 8.00 cm^3   area: 24.0 cm^2
filament    : 39.04 cm^3  ->  48.4 g PLA  (x10)
print time  : ~3.6 h (rough)
cost        : material 0.97 + machine 1.81
price       : 3.61  (margin 30%)
```

## How it works

1. It reads the STL, binary or ASCII, and detects which one from the file layout.
2. For a closed, consistently oriented mesh, volume is the sum of signed tetrahedra from each facet to a common reference vertex, taken in absolute value. Using a local origin limits rounding errors for parts far from the coordinate origin. Surface area comes from facet cross products.
3. The filament model:
   - shell volume = surface area × wall thickness *(capped at the part volume for thin parts)*
   - filament volume = shell + infill × (volume − shell)
   - mass = filament volume × material density (PLA, PETG, ABS, ASA, TPU, Nylon)
4. The print time comes from one volumetric rate, and the price is `(material + machine time) × (1 + margin)`.

The time is rough on purpose. Calibrate the rate once against your own slicer, as below.

## Usage

```bash
pip install numpy
python stlcost.py part.stl --material PETG --infill 0.3 --price 25 --copies 4
python stlcost.py -h        # all options: wall, rate, machine cost/h, margin
```

```python
import stlcost
q = stlcost.quote(stlcost.read_stl("part.stl"), material="PLA", infill=0.2)
print(q.mass_g, q.price)
```

### Calibrating print time

Slice one typical part in your slicer, note the filament volume and the time, and set `--rate` = filament mm³ / seconds. The default (3 mm³/s) is a middle value for a 0.4 mm nozzle at normal quality.

## Tests

```bash
pip install numpy pytest
pytest
```

Tests cover exact box volumes and areas, translation invariance, ASCII/binary round trips, solid vs. thin-shell parts, and price scaling with copies and margin. They run on every push via GitHub Actions.

## Roadmap

- Support material estimate from overhang area
- Detect non-watertight meshes and warn
- Batch mode: quote a whole folder into a CSV

## License

MIT
