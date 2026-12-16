"""Overlapping inference retains raster coverage and masks nodata."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


def test_blended_prediction(tmp_path):
    torch = pytest.importorskip("torch")
    from deadwoodai.learning.model import WoodUNet
    from deadwoodai.learning.run import predict_blended

    image = tmp_path/"rgb.tif"
    a = np.full((3, 43, 57), 100, dtype="uint8")
    a[:, :, -1] = 0
    with rasterio.open(image, "w", driver="GTiff", width=57, height=43, count=3, dtype="uint8",
                       crs=32612, transform=from_origin(500000, 5100000, 1, 1), nodata=0) as dst:
        dst.write(a)
    model = WoodUNet(8)
    checkpoint = tmp_path/"model.pt"
    torch.save(dict(configuration=dict(architecture="wood_unet_v1", base_channels=8,
                                       feature_recipe="rgb", input_channels=3),
                    model=model.state_dict()), checkpoint)
    result = predict_blended(image, checkpoint, tmp_path/"score.tif", core=32, stride=24, halo=8)
    with rasterio.open(result) as ds:
        p = ds.read(1)
        assert np.isfinite(p[:, :-1]).all()
        assert np.isnan(p[:, -1]).all()
        assert ds.tags()["blending"] == "normalized cosine"
    with pytest.raises(ValueError):
        predict_blended(image, checkpoint, tmp_path/"other.tif", core=32, stride=40)
