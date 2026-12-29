import numpy as np
import pytest

import stlcost


def test_box_volume_area_bbox():
    t = stlcost.box_mesh(10, 20, 30)
    assert stlcost.volume(t) == pytest.approx(6000)
    assert stlcost.surface_area(t) == pytest.approx(2 * (200 + 300 + 600))
    assert np.allclose(stlcost.bounding_box(t), [10, 20, 30])


def test_volume_independent_of_position():
    t = stlcost.box_mesh(5, 5, 5) + np.array([100.0, -40.0, 7.0])
    assert stlcost.volume(t) == pytest.approx(125)


@pytest.mark.parametrize("dtype,offset,dims", [
    (np.float32, 5000, (10, 20, 0.5)),
    (np.float64, 750000, (5.1, 5.1, 0.4)),
])
def test_translated_thin_part_keeps_volume_and_quote(dtype, offset, dims):
    part = stlcost.box_mesh(*dims)
    moved = (part + offset).astype(dtype)
    moved.setflags(write=False)
    q = stlcost.quote(moved)
    assert q.volume_mm3 == pytest.approx(np.prod(dims))
    assert q.price == pytest.approx(stlcost.quote(part).price)


def test_empty_mesh_has_zero_volume():
    assert stlcost.volume(np.empty((0, 3, 3))) == 0


@pytest.mark.parametrize("writer", ["ascii", "binary"])
def test_round_trip(tmp_path, writer):
    t = stlcost.box_mesh(12, 7, 3)
    p = tmp_path / "part.stl"
    getattr(stlcost, f"write_{writer}_stl")(p, t)
    back = stlcost.read_stl(p)
    assert back.shape == t.shape
    assert stlcost.volume(back) == pytest.approx(252, rel=1e-6)


def test_solid_print_uses_full_volume():
    q = stlcost.quote(stlcost.box_mesh(10, 10, 10), "PLA", infill=1.0)
    assert q.filament_cm3 == pytest.approx(1.0)
    assert q.mass_g == pytest.approx(1.24)


def test_thin_part_is_all_shell():
    # 1 mm plate: shell volume would exceed part volume, so it is capped
    q = stlcost.quote(stlcost.box_mesh(50, 50, 1), infill=0.0, wall=1.2)
    assert q.filament_cm3 == pytest.approx(2.5)


def test_copies_and_margin_scale_price():
    t = stlcost.box_mesh(20, 20, 20)
    one = stlcost.quote(t, margin=0.0)
    ten = stlcost.quote(t, margin=0.0, copies=10)
    assert ten.price == pytest.approx(10 * one.price)
    assert stlcost.quote(t, margin=0.5).price == pytest.approx(1.5 * one.price)


def test_bad_inputs():
    with pytest.raises(ValueError):
        stlcost.quote(stlcost.box_mesh(1, 1, 1), infill=1.5)
    with pytest.raises(KeyError):
        stlcost.quote(stlcost.box_mesh(1, 1, 1), material="WOOD")


def test_padded_binary_and_upper_case_ascii_files_are_read(tmp_path):
    t = stlcost.box_mesh(10, 20, 30)
    a, b = tmp_path / "a.stl", tmp_path / "b.stl"
    stlcost.write_binary_stl(a, t)
    a.write_bytes(a.read_bytes() + b"\0\0")            # some exporters pad the file
    stlcost.write_ascii_stl(b, t)
    b.write_text(b.read_text().upper())
    for p in (a, b):
        assert stlcost.volume(stlcost.read_stl(p)) == pytest.approx(6000)


def test_truncated_binary_file_is_rejected(tmp_path):
    p = tmp_path / "t.stl"
    stlcost.write_binary_stl(p, stlcost.box_mesh(10, 20, 30))
    p.write_bytes(p.read_bytes()[:-30])
    with pytest.raises(ValueError):
        stlcost.read_stl(p)


def test_nonsense_settings_are_rejected():
    t = stlcost.box_mesh(10, 10, 10)
    for kw in ({"copies": 0}, {"wall": -1}, {"rate_mm3_s": 0}):
        with pytest.raises(ValueError):
            stlcost.quote(t, **kw)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1e30])
def test_a_damaged_coordinate_gives_no_price(tmp_path, bad):
    tris = stlcost.box_mesh(10, 20, 30)
    tris[3, 1, 2] = bad
    for write in (stlcost.write_binary_stl, stlcost.write_ascii_stl):
        write(tmp_path / "bad.stl", tris)
        with pytest.raises(ValueError, match="damaged"):
            stlcost.read_stl(tmp_path / "bad.stl")


@pytest.mark.parametrize("line", ["vertex 1 2", "vertex 1 2 x", "vertex"])
def test_a_broken_text_file_is_refused(tmp_path, line):
    (tmp_path / "bad.stl").write_text("solid a\n" + (line + "\n") * 3)
    with pytest.raises(ValueError, match="not a valid STL"):
        stlcost.read_stl(tmp_path / "bad.stl")
