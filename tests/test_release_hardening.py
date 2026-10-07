import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from deadwoodai.pipeline import _write_zero_analysis
from deadwoodai.sam.run_amg_geotiff import _tile_grid_shape
from deadwoodai.timeseries import _set_naip_band_metadata

def test_small_raster_has_one_tile():
    assert _tile_grid_shape(167,167,1024,256) == (1,1)

def test_zero_analysis_is_explicit(tmp_path):
    _write_zero_analysis(tmp_path/"analysis")
    df=pd.read_csv(tmp_path/"analysis"/"cwd_indicators"/"cwd_summary.csv")
    c=df.loc[df["layer"]=="logs_centerlines"].iloc[0]
    assert int(c["n_features"]) == 0
    assert float(c["length_m_sum"]) == 0.0
    m=df.loc[df["layer"]=="logs_merged"].iloc[0]
    assert float(m["volume_proxy_m3_sum"]) == 0.0

def test_naip_metadata_is_rgb_nir(tmp_path):
    p=tmp_path/"naip.tif"
    profile={"driver":"GTiff","width":16,"height":16,"count":4,"dtype":"uint8",
             "crs":"EPSG:26912","transform":from_origin(0,16,1,1)}
    with rasterio.open(p,"w",**profile) as dst:
        dst.write(np.zeros((4,16,16),dtype=np.uint8))
    _set_naip_band_metadata(p)
    with rasterio.open(p) as ds:
        assert [v.name for v in ds.colorinterp[:4]] == ["red","green","blue","undefined"]
        assert ds.descriptions[:4] == ("Red","Green","Blue","NIR")
        assert ds.tags()["spectral_source"] == "NAIP"
        assert ds.tags()["nir_band"] == "4"
