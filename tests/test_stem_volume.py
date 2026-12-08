import math

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString,Polygon,box
from shapely.ops import unary_union

from deadwoodai.post.stem_volume import frustum_volume,profile_stems,write_pixel_grids,trace_stem_axes,quantify


def raster(path,*,origin=(0,30),shape=(300,300),pixel=.1):
    with rasterio.open(path,"w",driver="GTiff",width=shape[1],height=shape[0],count=1,
        dtype="uint8",crs=32611,transform=from_origin(*origin,pixel,pixel)) as dst:
        dst.write(np.ones(shape,np.uint8),1)
    return path


def test_cylinder_and_tapered_frustum_equations():
    assert frustum_volume(10,1,1)==pytest.approx(math.pi*2.5)
    assert frustum_volume(10,1,2)==pytest.approx(math.pi*10*7/12)
    with pytest.raises(ValueError):frustum_volume(10,-1,1)
    with pytest.raises(ValueError):frustum_volume(10,np.nan,1)


def test_crossing_logs_keep_one_polygon_but_measure_two_cylinders():
    geometry=box(0,4.5,10,5.5).union(box(4.5,0,5.5,10))
    polygons=gpd.GeoDataFrame(geometry=[geometry],crs=32611)
    original=geometry.wkb
    axes=gpd.GeoDataFrame(dict(stem_id=[1,2],source_id=[1,1],
        geometry=[LineString([(0,5),(10,5)]),LineString([(5,0),(5,10)])]),crs=32611)
    measured,profiles,segments=profile_stems(polygons,axes,pixel_size=.1)
    assert len(polygons)==1 and polygons.geometry.iloc[0].wkb==original
    assert np.allclose(measured.median_diameter_m,1)
    assert measured.volume_proxy_m3.sum()==pytest.approx(2*math.pi*2.5)
    assert profiles.crossing_excluded.any() and measured.inferred_volume_m3.sum()>0
    assert sum(frustum_volume(s["length_m"],s["d0"],s["d1"]) for s in segments)==pytest.approx(measured.volume_proxy_m3.sum())


def test_radial_taper_is_integrated_and_diameter_calibration_is_squared():
    polygons=gpd.GeoDataFrame(geometry=[Polygon([(0,4.5),(10,4),(10,6),(0,5.5)])],crs=32611)
    axes=gpd.GeoDataFrame(dict(stem_id=[1],source_id=[1],geometry=[LineString([(0,5),(10,5)])]),crs=32611)
    measured,_,_=profile_stems(polygons,axes,pixel_size=.1)
    scaled,_,_=profile_stems(polygons,axes,pixel_size=.1,diameter_scale=1.2)
    assert measured.volume_proxy_m3.iloc[0]==pytest.approx(frustum_volume(10,1,2))
    assert scaled.volume_proxy_m3.iloc[0]/measured.volume_proxy_m3.iloc[0]==pytest.approx(1.44)


def test_exact_grid_volume_not_centroid_allocation_and_overlap_area_union(tmp_path):
    reference=raster(tmp_path/"r.tif")
    # Two true stems sharing one projected footprint: additive volume, union area.
    geometry=box(1,4.5,29,5.5)
    polygons=gpd.GeoDataFrame(geometry=[geometry,geometry],crs=32611)
    axes=gpd.GeoDataFrame(dict(stem_id=[1,2],source_id=[1,2],
        geometry=[LineString([(1,5),(29,5)]),LineString([(1,5),(29,5)])]),crs=32611)
    measured,_,segments=profile_stems(polygons,axes,pixel_size=.1)
    result=write_pixel_grids(polygons,measured,segments,reference,tmp_path/"out")
    assert result[0]["wood_area_m2"]==pytest.approx(28)
    assert result[0]["modeled_volume_proxy_m3"]==pytest.approx(2*math.pi*28/4)
    assert result[1]["modeled_volume_proxy_m3"]==pytest.approx(result[0]["modeled_volume_proxy_m3"])
    with rasterio.open(tmp_path/"out/cwd_area_volume_10m.tif") as src:
        cells=src.read(3)
        assert np.count_nonzero(cells>0)==3
        assert np.sort(cells[cells>0])==pytest.approx(np.sort(np.array([9,10,9])*math.pi/2))


@pytest.mark.parametrize("line",[[(0,10),(30,10)],[(10,0),(10,30)]])
def test_axis_on_cell_boundary_is_never_double_counted(line,tmp_path):
    reference=raster(tmp_path/"r.tif")
    axis=LineString(line)
    polygons=gpd.GeoDataFrame(geometry=[axis.buffer(.5,cap_style=2)],crs=32611)
    axes=gpd.GeoDataFrame(dict(stem_id=[1],source_id=[1],geometry=[axis]),crs=32611)
    measured,_,segments=profile_stems(polygons,axes,pixel_size=.1)
    result=write_pixel_grids(polygons,measured,segments,reference,tmp_path/"out")
    assert result[0]["modeled_volume_proxy_m3"]==pytest.approx(math.pi*30/4)
    assert result[1]["modeled_volume_proxy_m3"]==pytest.approx(math.pi*30/4)


def test_taper_volume_is_exact_when_crossing_grid_boundaries(tmp_path):
    reference=raster(tmp_path/"r.tif")
    polygons=gpd.GeoDataFrame(geometry=[Polygon([(0,4.5),(30,4),(30,6),(0,5.5)])],crs=32611)
    axes=gpd.GeoDataFrame(dict(stem_id=[1],source_id=[1],geometry=[LineString([(0,5),(30,5)])]),crs=32611)
    measured,_,segments=profile_stems(polygons,axes,spacing_m=2.3,pixel_size=.1)
    write_pixel_grids(polygons,measured,segments,reference,tmp_path/"out")
    with rasterio.open(tmp_path/"out/cwd_area_volume_10m.tif") as src:
        values=src.read(3)[2]
    assert values==pytest.approx([frustum_volume(10,1,4/3),frustum_volume(10,4/3,5/3),frustum_volume(10,5/3,2)])


def test_unresolved_component_keeps_area_and_reports_unknown_volume(tmp_path):
    reference=raster(tmp_path/"r.tif")
    polygons=gpd.GeoDataFrame(geometry=[box(3,3,4,4)],crs=32611)
    measured=gpd.GeoDataFrame(dict(stem_id=[1],source_id=[1],volume_proxy_m3=[np.nan],
        geometry=[LineString([(3,3.5),(4,3.5)])]),crs=32611)
    result=write_pixel_grids(polygons,measured,[],reference,tmp_path/"out")
    assert result[0]["wood_area_m2"]==1
    assert result[0]["unmodeled_component_area_m2"]==1
    assert result[0]["modeled_volume_proxy_m3"]==0
    with rasterio.open(tmp_path/"out/cwd_volume_proxy_m3_10m.tif") as src:
        row,col=src.index(3.5,3.5)
        assert np.isnan(src.read(1)[row,col])


def test_internal_axes_cross_without_splitting_the_source_polygon(tmp_path):
    reference=raster(tmp_path/"r.tif")
    geometry=box(2,9.5,18,10.5).union(box(9.5,2,10.5,18))
    polygons=gpd.GeoDataFrame(geometry=[geometry],crs=32611)
    axes,_=trace_stem_axes(polygons,reference)
    assert len(axes)==2
    assert polygons.geometry.iloc[0].equals(geometry)
    assert all(line.difference(geometry.buffer(1e-8)).length<1e-6 for line in axes.geometry)


def test_quantification_primary_is_unsplit_and_cli_split_is_opt_in(tmp_path):
    from deadwoodai.cli import build_parser
    reference=raster(tmp_path/"r.tif")
    source=tmp_path/"p.gpkg"
    geometry=box(2,4.5,18,5.5)
    gpd.GeoDataFrame(geometry=[geometry],crs=32611).to_file(source,driver="GPKG")
    args=build_parser().parse_args(["cnn","quantify","--polygons",str(source),
        "--reference-raster",str(reference),"--output",str(tmp_path/"out")])
    assert args.split_junctions is False
    out=quantify(source,reference,tmp_path/"out")
    actual=gpd.read_file(out/"cnn_wood_unsplit.gpkg")
    assert len(actual)==1 and actual.geometry.iloc[0].equals(geometry)
    assert not (out/"optional_split").exists()


def test_duplicate_stem_identity_is_rejected():
    polygons=gpd.GeoDataFrame(geometry=[box(0,0,10,1)],crs=32611)
    axes=gpd.GeoDataFrame(dict(stem_id=[1,1],source_id=[1,1],
        geometry=[LineString([(0,.5),(10,.5)])]*2),crs=32611)
    with pytest.raises(ValueError,match="unique stem_id"):
        profile_stems(polygons,axes)


def test_satellite_grid_reference_sets_shared_ten_and_thirty_metre_origin(tmp_path):
    reference=raster(tmp_path/"r.tif")
    satellite=raster(tmp_path/"landsat.tif",origin=(15,45),shape=(1,1),pixel=30.)
    polygons=gpd.GeoDataFrame(geometry=[box(2,4.5,28,5.5)],crs=32611)
    axes=gpd.GeoDataFrame(dict(stem_id=[1],source_id=[1],geometry=[LineString([(2,5),(28,5)])]),crs=32611)
    measured,_,segments=profile_stems(polygons,axes,pixel_size=.1)
    result=write_pixel_grids(polygons,measured,segments,reference,tmp_path/"out",grid_reference=satellite)
    with rasterio.open(tmp_path/"out/cwd_area_volume_10m.tif") as fine, rasterio.open(tmp_path/"out/cwd_area_volume_30m.tif") as coarse:
        assert fine.transform.c==coarse.transform.c==-15
        assert fine.transform.f==coarse.transform.f==45
        assert fine.width==3*coarse.width and fine.height==3*coarse.height
    assert "supplied" in result[0]["alignment"]


def test_tiny_unmodeled_polygon_is_kept_without_fabricating_volume(tmp_path):
    import pandas as pd
    reference=raster(tmp_path/"r.tif")
    source=tmp_path/"small.gpkg"
    gpd.GeoDataFrame(geometry=[box(2,2,2.4,2.4)],crs=32611).to_file(source,driver="GPKG")
    out=quantify(source,reference,tmp_path/"out")
    assert len(gpd.read_file(out/"cnn_wood_unsplit.gpkg"))==1
    assert pd.read_csv(out/"radial_profiles.csv").empty
    with rasterio.open(out/"cwd_area_volume_10m.tif") as grid:
        assert np.nansum(grid.read(1))==pytest.approx(.16)
        assert np.nansum(grid.read(5))==pytest.approx(.16)
