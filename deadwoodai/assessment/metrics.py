"""Deterministic metrics. Unknown reference labels never become background."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def confusion_metrics(tp, fp, fn, tn):
    """Counts can be integer samples or design-weighted areas."""
    values=[float(x) for x in (tp,fp,fn,tn)]
    if any(not math.isfinite(x) or x<0 for x in values):
        raise ValueError("Confusion counts must be finite and nonnegative")
    tp,fp,fn,tn=values
    def ratio(a,b):
        return a/b if b else None
    precision,recall,specificity=ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(tn,tn+fp)
    denominator=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=precision,recall=recall,
                specificity=specificity,f1=ratio(2*tp,2*tp+fp+fn),
                iou=ratio(tp,tp+fp+fn),accuracy=ratio(tp+tn,tp+fp+fn+tn),
                balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,
                mcc=ratio(tp*tn-fp*fn,denominator))


def _counts(reference,predicted,weights):
    return [float(weights[condition].sum()) for condition in
            ((reference==1)&(predicted==1),(reference==0)&(predicted==1),
             (reference==1)&(predicted==0),(reference==0)&(predicted==0))]


def score_points(samples,predictions,reviews,*,reference_mode="human"):
    """Score sampled points; area weights reflect unequal stratum sampling.

    AI drafts remain provisional. Partial/uncertain reference coverage is
    reported; scores conditional on that subset are not whole-site accuracy.
    """
    if reference_mode not in ("human","ai"):
        raise ValueError("reference_mode must be human or ai")
    if samples.empty or predictions.empty:
        raise ValueError("Samples and predictions must not be empty")
    for frame,label in ((samples,"samples"),(reviews,"reviews")):
        if frame.sample_id.duplicated().any():
            raise ValueError(f"Duplicate IDs in {label}")
    if predictions.duplicated(["sample_id","method"]).any():
        raise ValueError("Duplicate prediction for a sample/method")
    if not set(predictions.sample_id).issubset(set(samples.sample_id)):
        raise ValueError("Predictions contain unknown sample IDs")
    if not set(reviews.sample_id).issubset(set(samples.sample_id)):
        raise ValueError("Reviews contain unknown sample IDs")
    if (samples.area_weight_m2<=0).any() or not np.isfinite(samples.area_weight_m2).all():
        raise ValueError("Positive finite sample area weights are required")
    frame=samples.merge(reviews,on="sample_id",how="left",validate="one_to_one")
    field="human_label" if reference_mode=="human" else "ai_label"
    if field not in frame:
        frame[field]="uncertain"
    invalid=frame[field].dropna().loc[~frame[field].dropna().isin(["wood","background","uncertain"])]
    if not invalid.empty:
        raise ValueError("Reference labels must be wood, background, or uncertain")
    frame["reference"]=frame[field].map({"wood":1,"background":0})
    if reference_mode=="human":
        reviewed=frame.get("human_reviewed",pd.Series(False,index=frame.index)).astype(str).str.lower().isin(["true","1","yes"])
        named=frame.get("human_reviewer",pd.Series("",index=frame.index)).fillna("").str.strip().ne("")
        frame.loc[~(reviewed&named),"reference"]=np.nan
    scored=[]
    for method,group in predictions.groupby("method",sort=True):
        if set(group.sample_id)!=set(samples.sample_id):
            raise ValueError(f"Method {method} does not cover exactly the sampled points")
        if not group.predicted.isin([0,1]).all():
            raise ValueError("Point predictions must be 0 or 1")
        paired=frame.merge(group[["sample_id","predicted"]],on="sample_id",validate="one_to_one")
        scopes=[*samples.site.unique(),"ALL_SITES"]
        if "site_role" in paired and (paired.site_role=="held_out_site").any():
            scopes.append("HELD_OUT_SITES")
        for site in scopes:
            subset=(paired if site=="ALL_SITES" else paired.loc[paired.site_role=="held_out_site"]
                    if site=="HELD_OUT_SITES" else paired.loc[paired.site==site])
            known=subset.loc[subset.reference.notna()]
            coverage=float(known.area_weight_m2.sum()/subset.area_weight_m2.sum())
            result=dict(site=site,method=method,reference_mode=reference_mode,
                        status="provisional_ai_reference" if reference_mode=="ai" else "human_reviewed_reference",
                        sample_points=len(subset),labelled_points=len(known),
                        uncertain_or_unreviewed_points=len(subset)-len(known),weighted_reference_coverage=coverage,
                        metric_scope="Conditional on assessed sample; not validated whole-map accuracy when reference coverage is incomplete.",
                        confidence_intervals="Not estimated for this small pilot; expand and adjudicate reference samples first.")
            if known.empty:
                result.update(status="awaiting_reference",counts=None,area_weighted_metrics=None)
            else:
                truth=known.reference.to_numpy()
                pred=known.predicted.to_numpy()
                result["counts"]=confusion_metrics(*_counts(truth,pred,np.ones(len(known))))
                result["area_weighted_metrics"]=confusion_metrics(*_counts(truth,pred,known.area_weight_m2.to_numpy()))
            scored.append(result)
    return scored


def score_masks(reference,prediction,*,threshold=.5,boundary_tolerance_m=.15,allow_missing=False):
    """Score same-grid masks/probabilities or polygons against 0/1/255 labels.

    Raster predictions must share the reference grid: resampling is an explicit
    upstream choice rather than an invisible source of evaluation differences.
    """
    with rasterio.open(reference) as ref:
        if ref.crs is None or not ref.crs.is_projected or not math.isclose(ref.crs.linear_units_factor[1],1.):
            raise ValueError("Reference needs a projected metre CRS")
        if ref.transform.b or ref.transform.d:
            raise ValueError("Use an unrotated evaluation grid")
        labels=ref.read(1)
        if not np.isin(labels,[0,1,255]).all():
            raise ValueError("Reference labels must be 0=background, 1=wood, 255=unknown")
        known=(labels!=255)&(ref.read_masks(1)>0)
        if not known.any():
            raise ValueError("No independent known reference labels; annotation is still pending")
        if Path(prediction).suffix.lower() in (".shp",".gpkg",".geojson"):
            import geopandas as gpd
            vectors=gpd.read_file(prediction)
            if vectors.crs is None:
                raise ValueError("Prediction polygons need a CRS")
            vectors=vectors.to_crs(ref.crs)
            predicted=(rasterize([(g,1) for g in vectors.geometry if g is not None and not g.is_empty],
                out_shape=ref.shape,transform=ref.transform,dtype="uint8")>0) if len(vectors) else np.zeros(ref.shape,bool)
            valid=np.ones(ref.shape,bool)
        else:
            with rasterio.open(prediction) as src:
                if (src.shape,src.crs,src.transform)!=(ref.shape,ref.crs,ref.transform):
                    raise ValueError("Prediction and reference grids differ; align them explicitly first")
                values=src.read(1)
                valid=np.isfinite(values)&(src.read_masks(1)>0)
                predicted=values>=threshold
        missing=int((known&~valid).sum())
        if missing and not allow_missing:
            raise ValueError("Prediction is missing inside known reference; use allow_missing explicitly to score a partial domain")
        domain=known&valid
        if not domain.any():
            raise ValueError("Prediction has no valid overlap with known reference")
        result=confusion_metrics(*_counts(labels[domain],predicted[domain].astype(int),np.ones(domain.sum())))
        pixel_area=abs(ref.transform.a*ref.transform.e)
        result.update(evaluated_pixels=int(domain.sum()),unknown_reference_pixels=int((~known).sum()),
                      missing_prediction_pixels=missing,reference_area_m2=float(domain.sum()*pixel_area),
                      confusion_area_m2={key:result[key]*pixel_area for key in ("tp","fp","fn","tn")})
        if boundary_tolerance_m<0:
            raise ValueError("Boundary tolerance cannot be negative")
        spacing=(abs(ref.transform.e),abs(ref.transform.a))
        distance_domain=ndi.distance_transform_edt(np.pad(domain,1),sampling=spacing)[1:-1,1:-1]
        interior=domain&(distance_domain>boundary_tolerance_m+max(spacing))
        truth=(labels==1)&domain
        pb=predicted&~ndi.binary_erosion(predicted)&interior
        rb=truth&~ndi.binary_erosion(truth)&interior
        bp=br=bf=hausdorff=None
        if pb.any() and rb.any():
            to_ref=ndi.distance_transform_edt(~rb,sampling=spacing)[pb]
            to_pred=ndi.distance_transform_edt(~pb,sampling=spacing)[rb]
            bp=float((to_ref<=boundary_tolerance_m).mean())
            br=float((to_pred<=boundary_tolerance_m).mean())
            bf=2*bp*br/(bp+br) if bp+br else 0.
            hausdorff=float(np.percentile(np.r_[to_ref,to_pred],95))
        elif pb.any() or rb.any():
            bp=0. if pb.any() else None
            br=0. if rb.any() else None
            bf=0.
        result["boundary"]=dict(tolerance_m=boundary_tolerance_m,precision=bp,recall=br,f1=bf,
                                 symmetric_distance_95_m=hausdorff,reference_pixels=int(rb.sum()),prediction_pixels=int(pb.sum()))
        return result


def score_objects(reference,prediction,*,iou_threshold=.5):
    """Maximum-cardinality one-to-one matching. Object TN is undefined."""
    import geopandas as gpd
    if not 0<iou_threshold<=1:
        raise ValueError("IoU threshold must be in (0,1]")
    ref=gpd.read_file(reference).reset_index(drop=True)
    pred=gpd.read_file(prediction).reset_index(drop=True)
    if ref.crs is None or pred.crs is None or not ref.crs.is_projected:
        raise ValueError("Object references and predictions need projected CRSs")
    pred=pred.to_crs(ref.crs)
    if (not ref.is_valid.all() or not pred.is_valid.all() or ref.is_empty.any() or pred.is_empty.any() or
            not ref.geom_type.isin(["Polygon","MultiPolygon"]).all() or not pred.geom_type.isin(["Polygon","MultiPolygon"]).all()):
        raise ValueError("Object geometries must be valid and nonempty")
    edges=[]
    for left,item in ref.iterrows():
        for right in pred.sindex.query(item.geometry,predicate="intersects"):
            other=pred.geometry.iloc[right]
            intersection=item.geometry.intersection(other).area
            union=item.geometry.area+other.area-intersection
            if union and intersection/union>=iou_threshold:
                edges.append((left,int(right)))
    matched=0
    if edges:
        rows,cols=zip(*edges)
        graph=csr_matrix((np.ones(len(edges)),(rows,cols)),shape=(len(ref),len(pred)))
        matched=int((maximum_bipartite_matching(graph,perm_type="column")>=0).sum())
    fp,fn=len(pred)-matched,len(ref)-matched
    return dict(tp=matched,fp=fp,fn=fn,tn=None,
                precision=matched/len(pred) if len(pred) else None,
                recall=matched/len(ref) if len(ref) else None,
                f1=2*matched/(2*matched+fp+fn) if 2*matched+fp+fn else None,
                iou_threshold=iou_threshold,matching="one-to-one maximum cardinality",
                unit="Input object rows: define visible-log instances before scoring; chambers are not automatically biological logs.")


def score_centerlines(reference,prediction,aoi,*,tolerance_m=.15):
    """Length-weighted proximity inside an independently annotated footprint."""
    import geopandas as gpd
    from shapely.ops import unary_union
    if tolerance_m<0:
        raise ValueError("Centerline tolerance cannot be negative")
    ref,pred,domain=(gpd.read_file(path) for path in (reference,prediction,aoi))
    if ref.crs is None or pred.crs is None or domain.crs is None or not ref.crs.is_projected:
        raise ValueError("Lines and annotation footprint need projected CRSs")
    import pyproj
    if not math.isclose(pyproj.CRS(ref.crs).axis_info[0].unit_conversion_factor,1.):
        raise ValueError("Reference centerlines must use metre units")
    if not ref.geom_type.isin(["LineString","MultiLineString"]).all() or not pred.geom_type.isin(["LineString","MultiLineString"]).all():
        raise ValueError("Centerline files must contain lines")
    domain=unary_union(domain.to_crs(ref.crs).geometry)
    r=unary_union(ref.geometry).intersection(domain)
    p=unary_union(pred.to_crs(ref.crs).geometry).intersection(domain)
    precision=p.intersection(r.buffer(tolerance_m)).length/p.length if p.length else None
    recall=r.intersection(p.buffer(tolerance_m)).length/r.length if r.length else None
    f1=(2*precision*recall/(precision+recall) if precision+recall else 0.) if precision is not None and recall is not None else None
    return dict(tolerance_m=tolerance_m,reference_length_m=r.length,predicted_length_m=p.length,
                length_precision=precision,length_recall=recall,length_f1=f1,
                relative_length_bias=(p.length-r.length)/r.length if r.length else None,
                scope="Only the independently annotated AOI; duplicate coincident linework is unioned.")
