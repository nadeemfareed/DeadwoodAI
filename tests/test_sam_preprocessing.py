"""The default versioned SAM preprocessing remains stable and deterministic."""
import numpy as np

from deadwoodai.sam.profiles import get_sam_profile
from deadwoodai.sam.utils_geo import preprocess_rgb_uint8


def test_reference_profile_preprocessing_is_deterministic():
    image = np.full((64, 64, 3), 100, dtype=np.uint8)
    image[12:25, 10:40] = 180
    config = get_sam_profile()["preprocess"]

    first = preprocess_rgb_uint8(image, config)
    second = preprocess_rgb_uint8(image, config)

    assert first.shape == image.shape
    assert first.dtype == np.uint8
    assert np.array_equal(first, second)
    assert "mode" not in config
