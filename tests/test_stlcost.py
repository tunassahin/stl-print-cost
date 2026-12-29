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


# ---------------------------------------------------------------- several parts in one file

def cube(at=0.0, size=20.0):
    return stlcost.box_mesh(size, size, size) + np.array([at, 0.0, 0.0])


def turned(t):
    return t[:, ::-1]


def test_a_part_written_inside_out_does_not_cancel_the_one_next_to_it():
    q = stlcost.quote(np.concatenate([cube(), turned(cube(30))]))
    assert q.volume_mm3 == pytest.approx(16000)
    assert q.parts == 2
    assert stlcost.volume(turned(cube())) == pytest.approx(8000)


def test_every_part_has_its_own_wall():
    plate = stlcost.box_mesh(20, 20, 1) + np.array([30.0, 0, 0])
    alone = sum(stlcost.quote(t).filament_cm3 for t in (cube(), plate))
    assert alone == pytest.approx(3.904 + 0.4)
    assert stlcost.quote(np.concatenate([cube(), plate])).filament_cm3 == pytest.approx(alone)


@pytest.mark.parametrize("flip", [False, True])
def test_a_hollow_is_taken_out_and_a_loose_part_in_it_counts(flip):
    hollow = turned(stlcost.box_mesh(10, 10, 10) + 5)
    ball = stlcost.box_mesh(4, 4, 4) + 8
    t = np.concatenate([ball, hollow, cube()])
    t = turned(t) if flip else t
    assert stlcost.volume(t) == pytest.approx(8000 - 1000 + 64)
    assert stlcost.quote(t).parts == 2


def test_a_turned_part_inside_the_box_of_another_but_not_in_it():
    # an L, and a cube in the corner the L leaves free
    frame = np.array([[0, 0], [30, 0], [30, 5], [5, 5], [5, 30], [0, 30]], float)
    faces = []
    for i in range(6):
        (ax, ay), (bx, by) = frame[i], frame[(i + 1) % 6]
        faces += [[(ax, ay, 0), (bx, by, 0), (bx, by, 5)], [(ax, ay, 0), (bx, by, 5), (ax, ay, 5)]]
    for a, b, c in ((0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)):
        faces += [[(*frame[k], 5) for k in (a, b, c)], [(*frame[k], 0) for k in (c, b, a)]]
    ell = np.array(faces, float)
    assert stlcost.volume(ell) == pytest.approx(275 * 5)
    other = turned(stlcost.box_mesh(4, 4, 4) + np.array([15.0, 15.0, 0.5]))
    q = stlcost.quote(np.concatenate([ell, other]))
    assert (q.volume_mm3, q.parts) == (pytest.approx(275 * 5 + 64), 2)


def test_the_user_is_told_about_separate_parts():
    assert stlcost.quote(cube()).warnings == ()
    (note,) = stlcost.quote(np.concatenate([cube(), cube(10)])).warnings
    assert "overlap" in note


@pytest.mark.parametrize("damage", ["missing", "turned"])
def test_a_mesh_that_is_not_closed_is_reported(damage):
    t = cube()
    if damage == "missing":
        t = t[:-1]
    else:
        t[4] = t[4, ::-1].copy()
    assert any("watertight" in n for n in stlcost.quote(t).warnings)


def test_round_off_between_neighbours_is_not_a_hole():
    t = cube() / 3
    t[2] += 2e-15
    assert stlcost.quote(t).warnings == ()


# ---------------------------------------------------------------- numbers

def test_far_from_the_origin():
    t = stlcost.box_mesh(2.1, 2.1, 2.1) + 900000
    for turn in range(3):
        assert stlcost.volume(np.roll(t, turn, axis=1)) == pytest.approx(9.261, rel=1e-6)


def test_small_integer_types_do_not_overflow():
    t = stlcost.box_mesh(50, 50, 50)
    assert stlcost.quote(t.astype("int16")).price == pytest.approx(stlcost.quote(t).price)


def test_the_ascii_writer_keeps_every_digit(tmp_path):
    t = stlcost.box_mesh(20, 20, 0.2) + 100000
    stlcost.write_ascii_stl(tmp_path / "a.stl", t)
    assert (stlcost.read_stl(tmp_path / "a.stl") == t).all()


def test_a_flat_mesh_has_no_price():
    with pytest.raises(ValueError, match="no volume"):
        stlcost.quote(stlcost.box_mesh(20, 20, 0))


@pytest.mark.parametrize("kw", [{"copies": 1.5}, {"copies": -1}, {"rate_mm3_s": -3}, {"price_per_kg": -20},
                                {"machine_per_hour": -1}, {"margin": -2}]
                         + [{k: v} for k in ("wall", "rate_mm3_s", "price_per_kg", "machine_per_hour", "margin", "infill", "copies")
                            for v in (float("nan"), float("inf"))])
def test_settings_that_make_no_sense(kw):
    with pytest.raises(ValueError):
        stlcost.quote(cube(), **kw)


# ---------------------------------------------------------------- files

@pytest.mark.parametrize("text", ["vertexX 30 0 0\nvertexX 0 30 0\nvertexX 0 0 30\n",
                                  "vertex 30 0 0\nvertex 0 30 0\nvertex 0 0 30\n",
                                  "solid a\n" + "vertex 1 2 3 4\n" * 3, "solid a\n" + "vertex 1 2 0x14\n" * 3,
                                  "solid a\n" + "vertex 1 2 1_0\n" * 3])
def test_text_that_only_looks_like_an_stl(tmp_path, text):
    (tmp_path / "a.stl").write_text(text)
    with pytest.raises(ValueError, match="not a valid STL"):
        stlcost.read_stl(tmp_path / "a.stl")


def test_a_spoiled_byte_is_not_dropped_from_a_number(tmp_path):
    p = tmp_path / "a.stl"
    stlcost.write_ascii_stl(p, cube())
    p.write_bytes(p.read_bytes().replace(b"20.0", b"2\xff.0"))
    with pytest.raises(ValueError):
        stlcost.read_stl(p)


@pytest.mark.parametrize("end", [b"\r", b"\r\n"])
def test_other_line_ends_and_a_name_with_an_accent(tmp_path, end):
    p = tmp_path / "a.stl"
    stlcost.write_ascii_stl(p, cube(), name="parca")
    p.write_bytes(b"\xef\xbb\xbf" + p.read_bytes().replace(b"\n", end).replace(b"parca", b"par\xe7a"))
    assert stlcost.volume(stlcost.read_stl(p)) == pytest.approx(8000)


# ---------------------------------------------------------------- parts that touch, and big files

def many_triangles(tris, times):
    """The same surface with every triangle cut in four, again and again."""
    for _ in range(times):
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tris = np.concatenate([np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return tris


def test_in_a_big_file_a_part_near_another_is_still_not_a_hollow():
    v = np.array([[0, 0, 0], [128, 0, 0], [0, 128, 0], [0, 0, 128]], float)
    corner = many_triangles(v[np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])], 7)
    cubes = [turned(stlcost.box_mesh(6, 6, 6) + 64 + 7 * np.array([i, j, k]))
             for i in range(9) for j in range(9) for k in range(8)]
    q = stlcost.quote(np.concatenate([corner, *cubes]))
    assert (q.volume_mm3, q.parts) == (pytest.approx(128**3 / 6 + 648 * 216), 649)


@pytest.mark.parametrize("at", [(20, 20, 20), (20, 20, 0), (20.0000001, 20.0000001, 20.0000001)])
def test_a_turned_part_that_touches_at_a_corner_or_an_edge(at):
    q = stlcost.quote(np.concatenate([cube(), turned(cube(size=20 if at[2] == 0 else 10) + np.array(at, float))]))
    assert (q.volume_mm3, q.parts) == (pytest.approx(16000 if at[2] == 0 else 9000), 2)


def test_faces_on_top_of_each_other_are_reported():
    for t in (np.concatenate([cube(), cube()]), np.concatenate([cube(), cube(20)])):
        assert any("on top of each other" in n for n in stlcost.quote(t).warnings)
    with pytest.raises(ValueError, match="no volume"):
        stlcost.quote(np.concatenate([cube(), turned(cube(20))]))


def test_an_empty_mesh_has_no_price():
    with pytest.raises(ValueError, match="no volume"):
        stlcost.quote(np.empty((0, 3, 3)))


def test_a_rate_that_makes_the_time_endless():
    with pytest.raises(ValueError, match="too large"):
        stlcost.quote(cube(), rate_mm3_s=1e-310)


def test_vertex_lines_without_facets_are_not_an_stl(tmp_path):
    p = tmp_path / "a.stl"
    stlcost.write_ascii_stl(p, cube())
    p.write_text("solidxxx\n" + "\n".join(x for x in p.read_text().splitlines() if "vertex" in x))
    with pytest.raises(ValueError, match="not a valid STL"):
        stlcost.read_stl(p)
