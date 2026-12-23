"""Connected stems must be split without deleting the CNN foreground."""
import cv2
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.features import shapes
from rasterio.transform import from_origin
from shapely.geometry import shape
from shapely.ops import unary_union

from deadwoodai.post.junction_split import chamber_interfaces, generalize_parts, split_mask, split_polygons


def make_mask(kind):
    mask=np.zeros((128,128),np.uint8)
    if kind=="straight":
        cv2.line(mask,(10,64),(116,64),1,7)
    elif kind=="T":
        cv2.line(mask,(10,64),(116,64),1,7)
        cv2.line(mask,(64,12),(64,64),1,7)
    elif kind=="X":
        cv2.line(mask,(15,15),(112,112),1,7)
        cv2.line(mask,(112,15),(15,112),1,7)
    elif kind=="L":
        cv2.line(mask,(25,15),(25,100),1,7)
        cv2.line(mask,(25,100),(115,100),1,7)
    return mask.astype(bool)


@pytest.mark.parametrize("kind,count",[("straight",1),("T",2),("X",3),("L",2)])
def test_stem_tracks_continue_straight_and_split_at_junctions_or_bends(kind,count):
    mask=make_mask(kind)
    children,paths,audit=split_mask(mask,pixel_size=.1)
    assert len(children)==count, audit
    assert np.array_equal(np.logical_or.reduce(children),mask)
    assert all(not (child & ~mask).any() for child in children)
    assert np.array_equal(np.sum(children,axis=0),mask.astype(int))
    assert audit["shared_pixels"] == 0
    assert all(path is not None and len(path)>1 for path in paths)
    if kind=="L": assert audit["bends"]==1


def test_t_cut_is_at_branch_entrance_and_trunk_keeps_its_full_width():
    mask=make_mask("T")
    children,_,_=split_mask(mask,pixel_size=.1)
    trunk=next(child for child in children if child[64,15] and child[64,110])
    branch=next(child for child in children if child[16,64])
    # Branch mouth is at the top wall of the horizontal trunk, not through its axis.
    assert trunk[60:69,60:69].all()
    assert not branch[60:69,60:69].any()
    assert np.array_equal(np.sum(children,axis=0),mask.astype(int))


def test_crossing_fragments_keep_track_id_without_overlapping_polygons():
    children,_,audit=split_mask(make_mask("X"),pixel_size=.1)
    assert len(children)==3
    assert sorted(audit["track_ids"].count(i) for i in set(audit["track_ids"]))==[1,2]
    assert not (np.sum(children,axis=0)>1).any()


@pytest.mark.parametrize("angle",[0,17,43,89])
def test_non_grid_aligned_sam_polygon_keeps_coverage(angle,tmp_path):
    from shapely import affinity

    mask=make_mask("T")
    transform=from_origin(300000,5000000,.1,.1)
    original=unary_union([shape(g).buffer(0) for g,_ in
        shapes(mask.astype("uint8"),mask=mask,transform=transform)])
    original=affinity.translate(affinity.rotate(original,angle),xoff=.013,yoff=.027)
    frame=gpd.GeoDataFrame(geometry=[original],crs=32611)
    reference=tmp_path/"grid.tif"
    with rasterio.open(reference,"w",driver="GTiff",width=256,height=256,count=1,
                       dtype="uint8",crs=32611,transform=transform) as dst:
        dst.write(np.zeros((256,256),np.uint8),1)
    parts,axes,audit=split_polygons(frame,reference)
    union=unary_union(parts.geometry)
    assert union.symmetric_difference(original).area < 1e-7
    assert sum(parts.area)-union.area < 1e-7
    assert parts.is_valid.all()


def test_utm_neck_cuts_do_not_create_false_sliver_overlaps(tmp_path):
    import json
    from pathlib import Path
    from affine import Affine

    # Independently intersecting transformed chambers with this source used to
    # duplicate 0.002 m2 at a neck. Cut the original world geometry directly.
    data=json.loads((Path(__file__).parent/"fixtures/junction_neck_precision.json").read_text())
    original=shape(data["geometry"])
    frame=gpd.GeoDataFrame(geometry=[original],crs=data["crs"])
    raster=tmp_path/"grid.tif"
    with rasterio.open(raster,"w",driver="GTiff",width=1,height=1,count=1,dtype="uint8",
                       crs=data["crs"],transform=Affine(*data["transform"])) as dst:
        dst.write(np.zeros((1,1),np.uint8),1)
    parts,_,audit=split_polygons(frame,raster)
    union=unary_union(parts.geometry)
    # The numerical regression is independent of how many safe necks survive
    # width-aware spur pruning. It must still perform a genuine vector split.
    assert len(parts)>=2
    assert sum(parts.area)-union.area < 1e-8
    assert union.symmetric_difference(original).area < 1e-7


def test_geospatial_split_conserves_area_and_generalized_lines_stay_inside(tmp_path):
    mask=make_mask("T")
    transform=from_origin(300000,5000000,.1,.1)
    geometries=[shape(g).buffer(0) for g,_ in shapes(mask.astype("uint8"),mask=mask,transform=transform)]
    original=unary_union(geometries)
    frame=gpd.GeoDataFrame(dict(candidate_id=[1],geometry=[original]),crs=32611)
    raster=tmp_path/"grid.tif"
    with rasterio.open(raster,"w",driver="GTiff",count=1,dtype="uint8",height=128,width=128,
                       crs=32611,transform=transform) as dst:
        dst.write(mask.astype("uint8"),1)
    parts,axes,audit=split_polygons(frame,raster)
    assert len(parts)==len(axes)==2
    assert unary_union(parts.geometry).symmetric_difference(original).area < 1e-7
    assert parts.geometry.is_valid.all()
    assert sum(parts.area)-unary_union(parts.geometry).area < 1e-7
    cuts=chamber_interfaces(parts)
    assert len(cuts)>0
    assert cuts.length.sum() < 1.2  # Cross the 0.9 m branch, never follow a long stem edge.
    assert all(line.difference(original.buffer(1e-8)).length < 1e-7 for line in cuts.geometry)
    generalized,lines=generalize_parts(parts,axes)
    assert len(lines)==2
    for _,line in lines.iterrows():
        polygon=generalized.loc[generalized.part_id==line.part_id].geometry.iloc[0]
        assert line.geometry.difference(polygon.buffer(1e-8)).length < 1e-6
        assert line.line_mode=="straight"
    assert all(g.difference(original).area < 1e-8 for g in generalized.geometry)


def test_overlap_merge_does_not_undo_a_deliberate_split():
    from shapely.geometry import box
    from deadwoodai.post.postprocess_pipeline import merge_overlaps_into_largest

    frame=gpd.GeoDataFrame(dict(split_src=[1,1],part_id=[1,2],
                                geometry=[box(0,0,10,1),box(1,0,11,1)]),crs=32611)
    assert len(merge_overlaps_into_largest(frame,show_progress=False))==1
    assert len(merge_overlaps_into_largest(frame,show_progress=False,preserve_split_siblings=True))==2


def test_gentle_curve_is_preserved_instead_of_cutting_a_straight_chord():
    from shapely.geometry import LineString

    # A smooth curved stem is not a sharp elbow or an intersection.
    x = np.linspace(10, 116, 150)
    y = 60 + 12*np.sin(np.pi*(x-10)/106)
    mask = np.zeros((128, 128), dtype=np.uint8)
    cv2.polylines(mask, [np.rint(np.c_[x, y]).astype(np.int32)], False, 1, 7)
    children, paths, audit = split_mask(mask.astype(bool), pixel_size=.1)
    assert len(children) == 1, audit
    assert audit["bends"] == 0
    assert np.array_equal(children[0], mask.astype(bool))

    # Independently check generalization on exact vector geometry as well.
    center = LineString(np.c_[x*.1, y*.1])
    polygon = center.buffer(.35)
    parts = gpd.GeoDataFrame(dict(part_id=[1], split_src=[1], geometry=[polygon]), crs=32611)
    axes = gpd.GeoDataFrame(dict(part_id=[1], split_src=[1], wid_est=[.7], geometry=[center]), crs=32611)
    generalized, lines = generalize_parts(parts, axes)
    assert len(lines) == 1
    assert lines.iloc[0].line_mode == "curved"
    assert lines.geometry.iloc[0].difference(polygon.buffer(1e-8)).length < 1e-6
    assert generalized.geometry.iloc[0].equals(polygon)


def test_junction_split_runs_before_shape_rejection(tmp_path):
    from deadwoodai.post.postprocess_pipeline import run_pipeline
    from deadwoodai.post.profiles import get_post_profile

    mask=make_mask("T")
    transform=from_origin(300000,5000000,.1,.1)
    original=unary_union([shape(g).buffer(0) for g,_ in shapes(mask.astype("uint8"),mask=mask,transform=transform)])
    frame=gpd.GeoDataFrame(dict(geometry=[original]),crs=32611)
    vector=tmp_path/"candidates.gpkg"
    frame.to_file(vector,driver="GPKG")
    raster=tmp_path/"grid.tif"
    with rasterio.open(raster,"w",driver="GTiff",width=128,height=128,count=1,dtype="uint8",
                       transform=transform,crs=32611) as dst:
        dst.write(mask.astype("uint8"),1)
    config=get_post_profile()
    config.update(min_area=.1,min_lw=3,min_elong=3,max_compact=.8)
    run_pipeline(vector,tmp_path/"post",**config,do_straighten=True,show_progress=False,
                 junction_split={"raster":raster})
    parts=gpd.read_file(tmp_path/"post/junction_parts.gpkg")
    logs=gpd.read_file(tmp_path/"post/logs_merged.shp")
    lines=gpd.read_file(tmp_path/"post/logs_centerlines.shp")
    assert len(parts)==len(logs)==len(lines)==2
    assert unary_union(parts.geometry).symmetric_difference(original).area < 1e-7
    assert sum(parts.area)-unary_union(parts.geometry).area < 1e-7
    generalized=gpd.read_file(tmp_path/"post/generalized_candidates.shp")
    assert unary_union(generalized.geometry).symmetric_difference(original).area < 1e-7
    assert (tmp_path/"post/junction_cuts.gpkg").is_file()


def test_branch_mouth_respects_local_wider_trunk():
    mask=np.zeros((140,150),np.uint8)
    cv2.line(mask,(10,80),(135,80),1,7)
    cv2.line(mask,(60,80),(135,80),1,15)
    trunk=mask.astype(bool).copy()
    cv2.line(mask,(95,15),(95,80),1,5)
    children,_,audit=split_mask(mask.astype(bool),pixel_size=.1)
    assert len(children)==2,audit
    continuing=next(child for child in children if child[80,15] and child[80,130])
    assert continuing[trunk].all()
    assert not any((child&trunk).any() for child in children if child is not continuing)
    assert np.array_equal(np.sum(children,axis=0),mask)


def test_short_frayed_stub_does_not_split_a_straight_stem():
    mask=np.zeros((128,128),np.uint8)
    cv2.line(mask,(10,64),(116,64),1,11)
    # A broad shoulder, shorter than one local stem width, is not a second arm.
    cv2.line(mask,(60,64),(60,55),1,7)
    children,_,audit=split_mask(mask.astype(bool),pixel_size=.1)
    assert len(children)==1,audit
    assert np.array_equal(children[0],mask.astype(bool))


@pytest.mark.parametrize("tip",[(112,20),(100,10)])
def test_oblique_branch_cut_keeps_the_whole_continuing_stem(tip):
    trunk=np.zeros((128,128),np.uint8)
    cv2.line(trunk,(10,75),(116,75),1,9)
    mask=trunk.copy()
    cv2.line(mask,(60,75),tip,1,5)
    children,_,audit=split_mask(mask.astype(bool),pixel_size=.1)
    assert len(children)==2,audit
    continuing=next(child for child in children if child[75,15] and child[75,110])
    assert continuing[trunk.astype(bool)].all()
    assert np.array_equal(np.sum(children,axis=0),mask)


def test_compound_chamber_flag_prevents_forced_straightening():
    from shapely.geometry import LineString,box
    stem=box(0,0,10,1).union(box(4,1,5,5))
    parts=gpd.GeoDataFrame(dict(part_id=[1],split_src=[1],split_flag=["review_multi"],geometry=[stem]),crs=32611)
    axes=gpd.GeoDataFrame(dict(part_id=[1],split_src=[1],wid_est=[1.],
        geometry=[LineString([(0,.5),(10,.5)])]),crs=32611)
    polygons,lines=generalize_parts(parts,axes)
    assert polygons.geometry.iloc[0].equals(stem)
    assert lines.line_mode.iloc[0]=="unresolved"


def test_arm_width_setting_is_exposed_in_post_cli():
    from deadwoodai.cli import build_parser
    args=build_parser().parse_args(["post","--in","a.gpkg","--out_dir","b",
        "--split-junctions","--reference-raster","rgb.tif","--min-arm-widths","2"])
    assert args.min_arm_widths==2


def test_real_compound_cnn_mouth_is_split_instead_of_rejecting_all_cuts(tmp_path):
    import json
    from pathlib import Path
    from affine import Affine
    data=json.loads((Path(__file__).parent/"fixtures/cnn_compound_mouth.json").read_text())
    original=shape(data["geometry"])
    grid=tmp_path/"grid.tif"
    with rasterio.open(grid,"w",driver="GTiff",width=1,height=1,count=1,dtype="uint8",
                       crs=data["crs"],transform=Affine(*data["transform"])) as dst:
        dst.write(np.zeros((1,1),np.uint8),1)
    parts,_,_=split_polygons(gpd.GeoDataFrame(geometry=[original],crs=data["crs"]),grid)
    assert len(parts)>1
    assert not chamber_interfaces(parts).empty
    union=unary_union(parts.geometry)
    assert union.symmetric_difference(original).area<1e-7
    assert sum(parts.area)-union.area<1e-8
