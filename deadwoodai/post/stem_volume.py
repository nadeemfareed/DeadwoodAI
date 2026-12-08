"""Unsplit wood footprints, internal stem axes and tapered-cylinder volume proxies.

Projected area is a polygon union. Volume adds separate stem hypotheses, including
their inferred crossing portions. Neither binary masks nor these geometric fits
establish true volume, hidden logs, internal hollows, or biological decay.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.features import rasterize,shapes
from rasterio.windows import Window,from_bounds
from scipy import ndimage as ndi
from shapely import affinity
from shapely.geometry import LineString,Point,box,shape
from shapely.ops import unary_union
from shapely.prepared import prep

from .junction_split import thin,_graph,_tracks,_split_bends


def frustum_volume(length,d0,d1):
    """Exact volume for linearly changing diameter, in metres and cubic metres."""
    if any(not math.isfinite(float(v)) or v<0 for v in (length,d0,d1)):
        raise ValueError("Use finite nonnegative lengths and diameters in metres")
    return math.pi*float(length)*(d0*d0+d0*d1+d1*d1)/12.


def line_parts(geometry):
    if geometry.geom_type=="LineString":
        return [geometry] if geometry.length>1e-9 else []
    return [line for part in getattr(geometry,"geoms",[]) for line in line_parts(part)]


def _check_crs(frame,src):
    if (frame.crs!=src.crs or src.crs is None or not src.crs.is_projected or
            not math.isclose(src.crs.linear_units_factor[1],1.) or src.transform.b or src.transform.d or
            not math.isclose(abs(src.transform.a),abs(src.transform.e),rel_tol=1e-6)):
        raise ValueError("Use matching projected metre CRS and an unrotated square-pixel reference")
    if (not frame.is_valid.all() or frame.is_empty.any() or
            not frame.geom_type.isin(["Polygon","MultiPolygon"]).all()):
        raise ValueError("Wood footprints must be valid nonempty polygons")


def trace_stem_axes(polygons,reference,*,min_length_m=1.,max_window_pixels=1500000):
    """Trace collinear internal tracks; never cut or rebuild the input polygons."""
    records=[];audit=[]
    with rasterio.open(reference) as src:
        _check_crs(polygons,src)
        pixel=abs(src.transform.a)
        for source_id,g in enumerate(polygons.geometry,1):
            window=from_bounds(*g.bounds,transform=src.transform)
            col,row=math.floor(window.col_off)-2,math.floor(window.row_off)-2
            width=math.ceil(window.col_off+window.width)-col+2
            height=math.ceil(window.row_off+window.height)-row+2
            if width*height>max_window_pixels:
                audit.append(dict(source_id=source_id,status="review_window",axes=0))
                continue
            transform=src.window_transform(Window(col,row,width,height))
            mask=rasterize([(g,1)],out_shape=(height,width),transform=transform,dtype="uint8")>0
            distance=ndi.distance_transform_edt(mask)
            edges,nodes,junctions=_graph(thin(mask))
            tracks=_tracks(edges,nodes,angle=25.,lookahead=.5/pixel,min_spur=.2/pixel,
                           thickness=distance,min_arm_widths=1.5)
            made=0
            for track_id,track in enumerate(tracks,1):
                indices=np.rint(track).astype(int)
                nominal=max(pixel,float(np.percentile(2*distance[indices[:,0],indices[:,1]]-1,35))*pixel)
                paths,_=_split_bends(track,angle=35.,lookahead=max(.5/pixel,1.5*nominal/pixel),min_piece=.5/pixel)
                for path in paths:
                    xy=np.asarray([transform@(float(p[1])+.5,float(p[0])+.5) for p in path])
                    if len(xy)<2:
                        continue
                    center=xy.mean(axis=0)
                    _,_,basis=np.linalg.svd(xy-center,full_matrices=False)
                    direction=basis[0]
                    projection=(xy-center)@direction
                    residual=np.abs((xy-center)@np.array([-direction[1],direction[0]]))
                    mode="straight"
                    if np.percentile(residual,95)<=max(2*pixel,.5*nominal):
                        # Extend to the visible tips, within this track's vicinity.
                        proposed=LineString([center+direction*(projection.min()-nominal),
                                             center+direction*(projection.max()+nominal)])
                    else:
                        mode="curved"
                        proposed=LineString(xy).simplify(pixel*.5)
                    candidates=line_parts(proposed.intersection(g))
                    if not candidates:
                        continue
                    path_line=LineString(xy)
                    axis=max(candidates,key=lambda line:line.intersection(path_line.buffer(nominal)).length)
                    if axis.length<min_length_m:
                        continue
                    records.append(dict(stem_id=len(records)+1,source_id=source_id,track_id=track_id,
                        axis_mode=mode,nominal_diameter_m=nominal,geometry=axis))
                    made+=1
            audit.append(dict(source_id=source_id,status="axes_proposed" if made else "review_no_axis",
                              axes=made,junctions=junctions))
            if source_id==1 or source_id%1000==0 or source_id==len(polygons):
                print(f"Internal stem axes {source_id}/{len(polygons)}; polygons unchanged",flush=True)
    return gpd.GeoDataFrame(records,columns=["stem_id","source_id","track_id","axis_mode",
        "nominal_diameter_m","geometry"],crs=polygons.crs),audit


def _cross_width(polygon,axis,s,probe_length,tangent_scale):
    center=axis.interpolate(float(s))
    before=axis.interpolate(max(0.,s-tangent_scale))
    after=axis.interpolate(min(axis.length,s+tangent_scale))
    tangent=np.array([after.x-before.x,after.y-before.y])
    norm=np.linalg.norm(tangent)
    if norm<1e-10:return np.nan
    normal=np.array([-tangent[1],tangent[0]])/norm
    p=np.array([center.x,center.y])
    sections=[line for line in line_parts(LineString([p-normal*probe_length,p+normal*probe_length]).intersection(polygon))
              if line.distance(center)<1e-7]
    return min((line.length for line in sections),default=np.nan)


def profile_stems(polygons,axes,*,spacing_m=.2,pixel_size=.05,diameter_scale=1.,max_gap_m=2.):
    """Measure normal transects, omit crossing-inflated widths, integrate taper.

    Axis rows must represent distinct stem hypotheses. Multiple stems may share
    one original source polygon. Crossing widths are inferred from clean parts.
    """
    if (spacing_m<=0 or pixel_size<=0 or diameter_scale<=0 or max_gap_m<=0 or
            not all(math.isfinite(v) for v in (spacing_m,pixel_size,diameter_scale,max_gap_m))):
        raise ValueError("Use positive finite profile parameters")
    if axes.crs!=polygons.crs or axes.stem_id.duplicated().any():
        raise ValueError("Axes need matching CRS and unique stem_id values")
    preliminary=[]
    for item in axes.itertuples():
        if item.source_id<1 or item.source_id>len(polygons) or item.geometry.geom_type!="LineString":
            raise ValueError("Each axis needs a valid one-based source_id and LineString geometry")
        axis=item.geometry
        polygon=polygons.geometry.iloc[int(item.source_id)-1]
        vertices=np.asarray(axis.coords)[:,:2]
        along=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(vertices,axis=0),axis=1))]
        positions=np.unique(np.r_[np.linspace(0,axis.length,max(4,math.ceil(axis.length/spacing_m)+1)),along])
        diagonal=math.hypot(polygon.bounds[2]-polygon.bounds[0],polygon.bounds[3]-polygon.bounds[1])+1
        raw=np.asarray([_cross_width(polygon,axis,s,diagonal,max(.1,2*pixel_size)) for s in positions])
        usable=raw[np.isfinite(raw)&(raw>0)]
        nominal=float(np.percentile(usable,35)) if len(usable) else np.nan
        preliminary.append(dict(item=item,axis=axis,s=positions,raw=raw,nominal=nominal))
    by_source=defaultdict(list)
    for entry in preliminary:by_source[entry["item"].source_id].append(entry)
    summaries=[];profiles=[];segments=[]
    for entry in preliminary:
        item,axis,s,raw=(entry[k] for k in ("item","axis","s","raw"))
        clean=np.isfinite(raw)&(raw>=pixel_size*.5)
        crossing=np.zeros(len(s),bool)
        for other in by_source[item.source_id]:
            if other is entry or not math.isfinite(other["nominal"]):
                continue
            limit=.6*(entry["nominal"]+other["nominal"])
            for k,position in enumerate(s):
                if other["axis"].distance(axis.interpolate(float(position)))<limit:
                    crossing[k]=True
        clean&=~crossing
        if clean.any():
            median=float(np.median(raw[clean]))
            clean&=raw<=max(3*median,median+2*pixel_size)
        status="profile_estimated"
        estimated=np.full(len(s),np.nan)
        if clean.sum()<3:
            status="review_insufficient_widths"
        else:
            known=s[clean]
            gaps=np.diff(np.r_[0.,known,axis.length])
            diameter=np.median(raw[clean])
            if gaps.max()>max(max_gap_m,3*diameter) or known[-1]-known[0]<.25*axis.length:
                status="review_unresolved_gap"
            elif axis.length<2*diameter:
                status="review_short_broad"
            else:
                smooth=ndi.median_filter(raw[clean],size=3,mode="nearest")
                estimated=np.interp(s,known,smooth)*diameter_scale
                if np.median(estimated)/pixel_size<3:status="profile_estimated_low_resolution"
        volume=0. if np.isfinite(estimated).all() else np.nan
        inferred_volume=0.
        for k,position in enumerate(s):
            profiles.append(dict(stem_id=int(item.stem_id),source_id=int(item.source_id),distance_m=float(position),
                diameter_raw_m=float(raw[k]),diameter_est_m=float(estimated[k]),
                width_observed=bool(clean[k]),crossing_excluded=bool(crossing[k]),status=status))
        if math.isfinite(volume):
            for k in range(len(s)-1):
                length=s[k+1]-s[k]
                if length<1e-10:continue
                d0,d1=estimated[k],estimated[k+1]
                value=frustum_volume(length,d0,d1)
                inferred=not (clean[k] and clean[k+1])
                segments.append(dict(stem_id=int(item.stem_id),source_id=int(item.source_id),
                    d0=float(d0),d1=float(d1),length_m=float(length),inferred=inferred,
                    geometry=LineString([axis.interpolate(float(s[k])),axis.interpolate(float(s[k+1]))])))
                volume+=value
                if inferred:inferred_volume+=value
        start,end=np.asarray(axis.coords)[[0,-1],:2]
        azimuth=math.degrees(math.atan2(end[0]-start[0],end[1]-start[1]))%180
        summaries.append(dict(stem_id=int(item.stem_id),source_id=int(item.source_id),length_m=axis.length,
            median_diameter_m=float(np.median(estimated)) if np.isfinite(estimated).all() else np.nan,
            volume_proxy_m3=volume,inferred_volume_m3=inferred_volume if math.isfinite(volume) else np.nan,
            inferred_sample_fraction=float((~clean).mean()),azimuth_north_0_180=azimuth,status=status,geometry=axis))
    cols=["stem_id","source_id","length_m","median_diameter_m","volume_proxy_m3","inferred_volume_m3",
          "inferred_sample_fraction","azimuth_north_0_180","status","geometry"]
    profile_columns=["stem_id","source_id","distance_m","diameter_raw_m","diameter_est_m",
                     "width_observed","crossing_excluded","status"]
    return gpd.GeoDataFrame(summaries,columns=cols,crs=polygons.crs),pd.DataFrame(profiles,columns=profile_columns),segments


def _observation_domain(reference):
    with rasterio.open(reference) as src:
        valid=src.read_masks(1)>0
        domain=unary_union([shape(g) for g,_ in shapes(valid.astype("uint8"),mask=valid,transform=src.transform)])
        if domain.is_empty:raise ValueError("Reference has no observed area")
        return domain,src.crs,src.bounds


def _segment_cells(segment,transform,height,width,domain):
    """Half-open grid ownership; split tapered volumes exactly at cell borders."""
    line=segment["geometry"]
    a,b=np.asarray(line.coords)[[0,-1],:2]
    delta=b-a
    clipped=line if domain.covers(line) else line.intersection(domain)
    for piece in line_parts(clipped):
        ends=np.asarray(piece.coords)[[0,-1],:2]
        denom=float(delta@delta)
        if denom==0:continue
        t0,t1=sorted(float((p-a)@delta/denom) for p in ends)
        values=[max(0.,t0),min(1.,t1)]
        for dimension,origin,step in ((0,transform.c,transform.a),(1,transform.f,transform.e)):
            if abs(delta[dimension])<1e-12:continue
            first,last=sorted((ends[0,dimension],ends[1,dimension]))
            indices=sorted(((first-origin)/step,(last-origin)/step))
            for index in range(math.floor(indices[0])+1,math.ceil(indices[1])):
                t=(origin+index*step-a[dimension])/delta[dimension]
                if t0+1e-12<t<t1-1e-12:values.append(t)
        values=sorted(set(values))
        for left,right in zip(values[:-1],values[1:]):
            if right-left<1e-12:continue
            midpoint=a+delta*((left+right)/2)
            col=math.floor((midpoint[0]-transform.c)/transform.a)
            row=math.floor((midpoint[1]-transform.f)/transform.e)
            if col==width and math.isclose(midpoint[0],transform.c+width*transform.a,abs_tol=1e-7):col-=1
            if row==height and math.isclose(midpoint[1],transform.f+height*transform.e,abs_tol=1e-7):row-=1
            if not (0<=row<height and 0<=col<width):continue
            length=segment["length_m"]*(right-left)
            d0=segment["d0"]+(segment["d1"]-segment["d0"])*left
            d1=segment["d0"]+(segment["d1"]-segment["d0"])*right
            yield row,col,frustum_volume(length,d0,d1),length


def write_pixel_grids(polygons,measured,segments,reference,output,*,grid_reference=None):
    """Write area-union and additive stem volumes on nested 10/30 m grids."""
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    domain,crs,bounds=_observation_domain(reference)
    if crs!=polygons.crs:raise ValueError("Coverage raster CRS differs from polygons")
    anchor_x=anchor_y=0.
    alignment="Provisional UTM origin; regenerate against the actual Landsat/HLS grid before satellite fitting."
    if grid_reference is not None:
        with rasterio.open(grid_reference) as ref:
            if ref.crs!=crs or ref.transform.b or ref.transform.d:
                raise ValueError("Grid reference needs matching CRS and an unrotated grid")
            if not math.isclose(abs(ref.transform.a),30.) or not math.isclose(abs(ref.transform.e),30.):
                raise ValueError("Satellite grid reference must be 30 m")
            anchor_x,anchor_y=ref.transform.c,ref.transform.f
        alignment="Aligned to the supplied 30 m satellite grid; 10 m subdivisions share its origin."
    left=anchor_x+math.floor((bounds.left-anchor_x)/30)*30
    right=anchor_x+math.ceil((bounds.right-anchor_x)/30)*30
    bottom=anchor_y+math.floor((bounds.bottom-anchor_y)/30)*30
    top=anchor_y+math.ceil((bounds.top-anchor_y)/30)*30
    wood=unary_union(polygons.geometry).intersection(domain)
    failed=set(range(1,len(polygons)+1))-set(measured.loc[measured.volume_proxy_m3.notna(),"source_id"].astype(int))
    failed.update(measured.loc[measured.volume_proxy_m3.isna(),"source_id"].astype(int))
    unresolved=unary_union([polygons.geometry.iloc[i-1] for i in sorted(failed)]).intersection(domain)
    prepared_domain=prep(domain);prepared_wood=prep(wood);prepared_unresolved=prep(unresolved)
    checks=[]
    for size in (10,30):
        width,height=round((right-left)/size),round((top-bottom)/size)
        if width*height>10000000:raise ValueError("AOI exceeds the in-memory grid limit; process spatial tiles")
        transform=Affine(size,0,left,0,-size,top)
        data=np.zeros((8,height,width),dtype=np.float64)
        for row in range(height):
            for col in range(width):
                cell=box(left+col*size,top-(row+1)*size,left+(col+1)*size,top-row*size)
                coverage=cell.intersection(domain).area if prepared_domain.intersects(cell) else 0.
                if coverage<=1e-10:
                    data[:,row,col]=np.nan;continue
                data[5,row,col]=coverage
                if prepared_wood.intersects(cell):data[0,row,col]=wood.intersection(cell).area
                data[1,row,col]=data[0,row,col]/coverage
                if prepared_unresolved.intersects(cell):data[4,row,col]=unresolved.intersection(cell).area
        for segment in segments:
            for row,col,value,length in _segment_cells(segment,transform,height,width,domain):
                if not math.isfinite(data[5,row,col]):continue
                data[2,row,col]+=value
                if segment["inferred"]:data[3,row,col]+=value
                data[6,row,col]+=length
        data[7]=np.divide(data[2]*10000,data[5],out=np.full((height,width),np.nan),where=data[5]>0)
        path=out/f"cwd_area_volume_{size}m.tif"
        names=["wood_union_area_m2","wood_fraction_of_observed_area","modeled_volume_proxy_m3",
            "inferred_profile_volume_m3","unmodeled_component_wood_area_m2","observed_area_m2",
            "modeled_axis_length_m","modeled_volume_proxy_m3_per_ha"]
        with rasterio.open(path,"w",driver="GTiff",width=width,height=height,count=8,dtype="float64",
                crs=crs,transform=transform,nodata=np.nan,compress="deflate") as dst:
            dst.write(data)
            for band,name in enumerate(names,1):dst.set_band_description(band,name)
            dst.update_tags(volume_status="Unvalidated geometric proxy; inspect unmodeled wood and inferred widths. Not total under-canopy or internally decayed wood volume.",
                alignment=alignment,area_policy="Union projected footprints; overlaps counted once for area, distinct stem hypotheses add volume.")
        single_layers={"wood_area_m2":data[0],"wood_fraction":data[1],
            "volume_proxy_modeled_components_m3":data[2],"unmodeled_wood_area_m2":data[4],
            "volume_proxy_m3":np.where(data[4]<=1e-6,data[2],np.nan)}
        for name,values in single_layers.items():
            with rasterio.open(out/f"cwd_{name}_{size}m.tif","w",driver="GTiff",width=width,height=height,
                count=1,dtype="float64",crs=crs,transform=transform,nodata=np.nan,compress="deflate") as dst:
                dst.write(values,1);dst.set_band_description(1,name)
                dst.update_tags(alignment=alignment,volume_status="Unvalidated geometric proxy. Main volume layer is unknown where a detected component is unmodeled.",
                    allocation="Stem-axis longitudinal allocation; lateral cross-section spread across pixel boundaries is an approximation.")
        rows=[]
        for row,col in np.argwhere(np.isfinite(data[5])):
            x,y=transform@(float(col)+.5,float(row)+.5)
            rows.append(dict(row=int(row),col=int(col),x=x,y=y,**dict(zip(names,data[:,row,col]))))
        pd.DataFrame(rows).to_csv(out/f"cwd_area_volume_{size}m.csv",index=False)
        checks.append(dict(cell_size_m=size,wood_area_m2=float(np.nansum(data[0])),
            modeled_volume_proxy_m3=float(np.nansum(data[2])),unmodeled_component_area_m2=float(np.nansum(data[4])),
            observed_area_m2=float(np.nansum(data[5])),alignment=alignment,path=str(path.resolve())))
    if any(not math.isclose(record["wood_area_m2"],wood.area,abs_tol=1e-5) for record in checks):
        raise RuntimeError("Wood-area allocation failed conservation")
    if not math.isclose(checks[0]["modeled_volume_proxy_m3"],checks[1]["modeled_volume_proxy_m3"],abs_tol=1e-6):
        raise RuntimeError("10 m and 30 m grids do not conserve the same modeled volume")
    return checks


def quantify(polygons_path,reference,output,*,axes_path=None,coverage_reference=None,grid_reference=None,
             spacing_m=.2,min_length_m=1.,diameter_scale=1.,split_junctions=False):
    """Default primary output: exact, unsplit input footprints plus radial models."""
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=True)
    polygons=gpd.read_file(polygons_path)
    with rasterio.open(reference) as src:
        _check_crs(polygons,src);pixel=abs(src.transform.a)
    original=[g.wkb for g in polygons.geometry]
    primary=polygons.copy();primary["source_id"]=np.arange(1,len(primary)+1)
    primary.to_file(out/"cnn_wood_unsplit.gpkg",driver="GPKG")
    from .clean_select_logs import write_shp
    write_shp(primary,out/"cnn_wood_unsplit.shp")
    if axes_path is None:
        axes,audit=trace_stem_axes(primary,reference,min_length_m=min_length_m)
    else:
        axes=gpd.read_file(axes_path);audit=[]
    measured,profiles,segments=profile_stems(primary,axes,spacing_m=spacing_m,pixel_size=pixel,diameter_scale=diameter_scale)
    axes.to_file(out/"stem_axes_proposed.gpkg",driver="GPKG")
    measured.to_file(out/"stem_axes_measured.gpkg",driver="GPKG")
    measured.drop(columns="geometry").to_csv(out/"stem_measurements.csv",index=False)
    profiles.to_csv(out/"radial_profiles.csv",index=False)
    segment_frame=gpd.GeoDataFrame(segments,columns=["stem_id","source_id","d0","d1","length_m","inferred","geometry"],crs=primary.crs)
    segment_frame.to_file(out/"profile_segments.gpkg",driver="GPKG")
    pd.DataFrame(audit).to_csv(out/"axis_audit.csv",index=False)
    grids=write_pixel_grids(primary,measured,segments,coverage_reference or reference,out,grid_reference=grid_reference)
    if split_junctions:
        from .junction_split import split_polygons,chamber_interfaces
        optional=out/"optional_split";optional.mkdir(exist_ok=True)
        parts,_,_=split_polygons(primary,reference)
        parts.to_file(optional/"junction_parts.gpkg",driver="GPKG")
        chamber_interfaces(parts).to_file(optional/"junction_cuts.gpkg",driver="GPKG")
    reloaded=gpd.read_file(out/"cnn_wood_unsplit.gpkg")
    if original!=[g.wkb for g in reloaded.geometry]:raise RuntimeError("Primary polygon geometries changed")
    manifest=dict(primary="cnn_wood_unsplit.gpkg",polygons_unchanged=True,polygon_splitting_enabled=split_junctions,
        volume_model="Perpendicular diameter profiles integrated as circular frusta; crossings interpolated from non-crossing widths when supported.",
        volume_status="Unvalidated geometry-based proxy, not true wood volume. Stem hypotheses, width bias, occlusion, taper, hollows and flattening need reference calibration.",
        diameter_scale=diameter_scale,sampling_spacing_m=spacing_m,min_axis_length_m=min_length_m,
        area_policy="All unsplit wood footprints retained; union prevents area double counting.",
        incomplete_volume_policy="Modeled-component volume is not the total where unmodeled_component_wood_area_m2 is positive.",
        pixel_allocation="Longitudinal sub-frustum volumes are integrated at cell boundaries using the stem axis. Lateral cross-sectional spread into adjacent cells is approximated; no centroid-only assignment.",
        grids=grids,inference_rerun=False,gpu_used=False)
    (out/"quantification_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
    return out
