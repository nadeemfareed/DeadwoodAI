import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box,LineString

from deadwoodai.assessment.metrics import confusion_metrics,score_points,score_masks,score_objects,score_centerlines


def test_confusion_and_undefined_metrics():
    metric=confusion_metrics(3,1,2,4)
    assert metric["precision"]==.75
    assert metric["recall"]==.6
    assert metric["iou"]==.5
    assert metric["accuracy"]==.7
    assert metric["f1"]==pytest.approx(6/9)
    assert confusion_metrics(0,0,0,10)["f1"] is None
    assert confusion_metrics(0,0,0,0)["accuracy"] is None
    with pytest.raises(ValueError): confusion_metrics(1,-1,0,0)


def point_frames():
    samples=pd.DataFrame(dict(sample_id=["a","b","c","d"],site=["A"]*4,
                             site_role=["held_out_site"]*4,area_weight_m2=[1.,2.,3.,4.]))
    predictions=pd.DataFrame(dict(sample_id=["a","b","c","d"],method=["model"]*4,predicted=[1,1,0,0]))
    reviews=pd.DataFrame(dict(sample_id=["a","b","c","d"],ai_label=["wood","background","wood","uncertain"],
                             human_label=["wood"]*4,human_reviewed=[False]*4,human_reviewer=[""]*4))
    return samples,predictions,reviews


def test_ai_labels_cannot_silently_become_human_reference_and_unknown_is_not_tn():
    samples,predictions,reviews=point_frames()
    human=score_points(samples,predictions,reviews)
    assert all(row["status"]=="awaiting_reference" and row["counts"] is None for row in human)
    ai=score_points(samples,predictions,reviews,reference_mode="ai")[0]
    assert ai["counts"]["tp"]==ai["counts"]["fp"]==ai["counts"]["fn"]==1
    assert ai["counts"]["tn"]==0
    assert ai["weighted_reference_coverage"]==.6
    assert ai["area_weighted_metrics"]["recall"]==.25
    assert ai["status"]=="provisional_ai_reference"


def test_duplicate_predictions_and_incomplete_methods_are_rejected():
    samples,predictions,reviews=point_frames()
    with pytest.raises(ValueError): score_points(samples,pd.concat([predictions,predictions.iloc[[0]]]),reviews)
    with pytest.raises(ValueError): score_points(samples,predictions.iloc[:3],reviews)
    reviews["human_reviewed"]="false"
    reviews["human_reviewer"]="reviewer"
    assert score_points(samples,predictions,reviews)[0]["counts"] is None


def write_raster(path,data,*,transform=None,nodata=255):
    with rasterio.open(path,"w",driver="GTiff",width=data.shape[1],height=data.shape[0],
                       count=1,dtype=str(data.dtype),crs=32611,
                       transform=transform or from_origin(300000,5000000,.1,.1),nodata=nodata) as dst:
        dst.write(data,1)


def test_pixel_metrics_unknown_exclusion_and_missing_prediction(tmp_path):
    reference=np.array([[1,1,0],[0,255,0]],dtype=np.uint8)
    prediction=np.array([[1,0,1],[0,1,0]],dtype=np.uint8)
    ref,pred=tmp_path/"r.tif",tmp_path/"p.tif"
    write_raster(ref,reference);write_raster(pred,prediction)
    result=score_masks(ref,pred)
    assert [result[k] for k in ("tp","fp","fn","tn")]==[1,1,1,2]
    assert result["evaluated_pixels"]==5 and result["unknown_reference_pixels"]==1
    prediction[0,0]=255;write_raster(pred,prediction)
    with pytest.raises(ValueError,match="missing"):score_masks(ref,pred)
    assert score_masks(ref,pred,allow_missing=True)["missing_prediction_pixels"]==1


def test_no_reference_or_different_grid_cannot_produce_fake_scores(tmp_path):
    ref,pred=tmp_path/"r.tif",tmp_path/"p.tif"
    write_raster(ref,np.full((8,8),255,np.uint8));write_raster(pred,np.zeros((8,8),np.uint8))
    with pytest.raises(ValueError,match="No independent"):score_masks(ref,pred)
    write_raster(ref,np.zeros((8,8),np.uint8))
    write_raster(pred,np.zeros((8,8),np.uint8),transform=from_origin(300000,5000000,.2,.2))
    with pytest.raises(ValueError,match="grids differ"):score_masks(ref,pred)


def test_boundary_perfect_match_and_shift(tmp_path):
    a=np.zeros((40,40),np.uint8);a[12:25,12:25]=1
    ref,pred=tmp_path/"r.tif",tmp_path/"p.tif"
    write_raster(ref,a);write_raster(pred,a)
    assert score_masks(ref,pred)["boundary"]["f1"]==1
    write_raster(pred,np.roll(a,1,axis=1))
    b=score_masks(ref,pred,boundary_tolerance_m=.15)["boundary"]
    assert b["f1"]==1 and b["symmetric_distance_95_m"]==pytest.approx(.1)


def test_object_matching_counts_duplicate_as_fp_and_no_invented_tn(tmp_path):
    ref,pred=tmp_path/"r.gpkg",tmp_path/"p.gpkg"
    gpd.GeoDataFrame(geometry=[box(0,0,2,1),box(5,0,7,1)],crs=32611).to_file(ref,driver="GPKG")
    gpd.GeoDataFrame(geometry=[box(0,0,2,1),box(0,0,2,1),box(15,0,17,1)],crs=32611).to_file(pred,driver="GPKG")
    result=score_objects(ref,pred)
    assert (result["tp"],result["fp"],result["fn"],result["tn"])==(1,2,1,None)


def test_centerline_aoi_excludes_unannotated_external_lines(tmp_path):
    ref,pred,aoi=[tmp_path/(key+".gpkg") for key in ("r","p","a")]
    gpd.GeoDataFrame(geometry=[LineString([(0,0),(10,0)])],crs=32611).to_file(ref,driver="GPKG")
    gpd.GeoDataFrame(geometry=[LineString([(0,.05),(10,.05)]),LineString([(30,0),(40,0)])],crs=32611).to_file(pred,driver="GPKG")
    gpd.GeoDataFrame(geometry=[box(-1,-1,11,1)],crs=32611).to_file(aoi,driver="GPKG")
    result=score_centerlines(ref,pred,aoi)
    assert result["length_f1"]==1
    assert result["predicted_length_m"]==10


def test_assessment_cli_has_all_modes():
    from deadwoodai.cli import build_parser
    args=build_parser().parse_args(["assess","points","--samples","a.csv","--predictions","b.csv","--reviews","c.csv","--output","d.json"])
    assert args.reference_mode=="human"


def test_misspelled_reference_is_rejected_instead_of_silently_excluded():
    samples,predictions,reviews=point_frames()
    reviews.loc[0,"ai_label"]="wod"
    with pytest.raises(ValueError,match="Reference labels"):
        score_points(samples,predictions,reviews,reference_mode="ai")


def test_boundary_missing_all_wood_is_zero_f1(tmp_path):
    a=np.zeros((40,40),np.uint8);a[12:25,12:25]=1
    ref,pred=tmp_path/"r.tif",tmp_path/"p.tif"
    write_raster(ref,a);write_raster(pred,np.zeros_like(a))
    boundary=score_masks(ref,pred)["boundary"]
    assert boundary["f1"]==0 and boundary["recall"]==0
    assert boundary["precision"] is None


def test_blind_pack_has_reproducible_probability_weights_and_no_automatic_truth(tmp_path):
    from deadwoodai.assessment.review import prepare_review
    src=tmp_path/"rgb.tif";strata=tmp_path/"strata.tif"
    with rasterio.open(src,"w",driver="GTiff",width=20,height=20,count=3,dtype="uint8",
                       crs=32611,transform=from_origin(300000,5000000,.5,.5)) as dst:
        dst.write(np.full((3,20,20),90,np.uint8))
    groups=np.tile(np.arange(4,dtype=np.uint8),(20,5))
    write_raster(strata,groups,transform=from_origin(300000,5000000,.5,.5))
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps(dict(sites=[dict(site="held",site_role="held_out_site",
        original_rgb=str(src),strata_raster=str(strata))])))
    packs=[prepare_review(manifest,tmp_path/name,per_stratum=2,seed=7) for name in ("one","two")]
    samples=pd.read_csv(packs[0]/"sampling.csv")
    assert len(samples)==8 and samples.sample_id.is_unique
    assert samples.inclusion_probability.eq(.02).all()
    assert samples.area_weight_m2.sum()==100
    assert (packs[0]/"sampling.csv").read_bytes()==(packs[1]/"sampling.csv").read_bytes()
    for target in (packs[0]/"reference_templates").glob("*.tif"):
        with rasterio.open(target) as ref: assert np.all(ref.read(1)==255)
    ui=(packs[0]/"review.html").read_text(encoding="utf-8")
    assert '"stratum"' not in ui and '"ai_label"' not in ui
    assert '"site"' not in ui and 'I personally reviewed' in ui


def test_polygon_census_distinguishes_feature_rows_parts_and_extent(tmp_path):
    from shapely.geometry import MultiPolygon
    from deadwoodai.assessment.census import polygon_census
    image,polys=tmp_path/"rgb.tif",tmp_path/"p.gpkg"
    transform=from_origin(300000,5000000,.5,.5)
    with rasterio.open(image,"w",driver="GTiff",width=20,height=20,count=3,dtype="uint8",
                       crs=32611,transform=transform) as dst:
        dst.write(np.full((3,20,20),90,np.uint8))
    gpd.GeoDataFrame(geometry=[MultiPolygon([box(300001,4999991,300002,4999992),
        box(300003,4999991,300004,4999992)]),box(300030,4999991,300031,4999992)],crs=32611).to_file(polys,driver="GPKG")
    out=tmp_path/"census"
    record=polygon_census(image,{"CNN chambers":polys},out,site="TH_A",size=20)[0]
    assert record["source_features"]==2
    assert record["plotted_polygon_features"]==1 and record["polygon_parts"]==2
    assert record["sum_polygon_area_inside_image_m2"]==2
    ui=(out/"polygons.html").read_text(encoding="utf-8")
    assert "TH_A" in ui and "__WIDTH__" not in ui and "L1-000001" in ui
