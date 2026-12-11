from deadwoodai.post.profiles import get_post_profile
from deadwoodai.sam.profiles import get_sam_profile


def test_reference_profiles_are_stable_and_independent():
    sam = get_sam_profile()
    assert sam["tile_size"] == 1024
    assert sam["overlap"] == 256
    assert sam["pred_iou_thresh"] == 0.65
    post = get_post_profile()
    assert post["rect_fill_min"] == 0.92
    assert post["min_lw"] == 6.0
    post["min_lw"] = 99
    assert get_post_profile()["min_lw"] == 6.0


def test_cnn_conservative_profile_keeps_small_irregular_candidates():
    cnn = get_post_profile("deadwoodai-cnn-conservative-v1")
    assert cnn["min_area"] == 0.02
    assert cnn["min_len"] == 0.25
    assert cnn["min_lw"] == 1.0
    assert cnn["min_elong"] == 1.0
    assert cnn["max_compact"] == 1.0
    assert get_post_profile()["min_lw"] == 6.0
