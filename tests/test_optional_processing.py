import numpy as np
from deadwoodai.sam.utils_geo import preprocess_rgb_uint8

def test_p3_mode_is_opt_in():
    img=np.full((64,64,3),100,dtype=np.uint8)
    img[12:25,10:40]=180
    assert np.array_equal(preprocess_rgb_uint8(img,{"enable":False,"mode":"illumination-clahe"}),img)
    result=preprocess_rgb_uint8(img,{"enable":True,"mode":"illumination-clahe"})
    assert result.shape==img.shape and result.dtype==np.uint8

def test_profiles_are_unchanged():
    from deadwoodai.sam.profiles import get_sam_profile
    p=get_sam_profile()
    assert p["preprocess"]["enable"] is True
    assert "mode" not in p["preprocess"]
