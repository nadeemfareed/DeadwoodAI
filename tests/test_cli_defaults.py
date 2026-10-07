from deadwoodai.cli import build_parser
from deadwoodai.post.profiles import get_post_profile

def test_post_cli_uses_reference_profile():
    p = get_post_profile()
    a = build_parser().parse_args(["post", "--in", "x.gpkg", "--out_dir", "out"])
    assert a.rect_fill_min == p["rect_fill_min"]
    assert a.box_max_elong == p["box_max_elong"]
    assert a.max_area == p["max_area"]
    assert a.max_wid == p["max_wid"]
    assert a.max_len == p["max_len"]
    assert a.min_lw == p["min_lw"]
    assert a.overlap_ratio == p["overlap_ratio"]
