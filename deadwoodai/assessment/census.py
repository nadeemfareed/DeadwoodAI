"""Plot and count polygon features without treating predictions as reference logs."""
from __future__ import annotations

import html
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from shapely.geometry import box


def polygon_census(image, layers, output, *, site="site", size=2048):
    """Count valid polygon rows intersecting the RGB extent; preserve source IDs.

    MultiPolygons count as one feature row and report their part count separately.
    The viewer geometry is simplified only by rounding display coordinates; the
    original vectors are never modified and all area values use native geometry.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    if not layers:
        raise ValueError("At least one named polygon layer is required")
    out=Path(output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    with rasterio.open(image) as src:
        if src.crs is None or not src.crs.is_projected or not np.isclose(src.crs.linear_units_factor[1],1.):
            raise ValueError("Polygon census image needs a projected metre CRS")
        if src.transform.b or src.transform.d:
            raise ValueError("Polygon census requires an unrotated RGB grid")
        w,h=(max(1,round(src.width*min(1,size/max(src.width,src.height)))),
             max(1,round(src.height*min(1,size/max(src.width,src.height)))))
        rgb=src.read([1,2,3],out_shape=(3,h,w),resampling=Resampling.average).transpose(1,2,0)
        if rgb.dtype!=np.uint8:
            raise ValueError("Census display requires RGB uint8; calibrate it explicitly first")
        extent=src.bounds;crs=src.crs
    Image.fromarray(rgb).save(out/"original_display.png")
    footprint=box(*extent)
    stats=[];features=[];views=[]
    cols=2;rows=(len(layers)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(14,7*rows),squeeze=False)
    def display_xy(coords):
        return [[round((x-extent.left)/(extent.right-extent.left)*w,2),
                 round((extent.top-y)/(extent.top-extent.bottom)*h,2)] for x,y,*_ in coords]
    for index,(name,path) in enumerate(layers.items()):
        frame=gpd.read_file(path)
        if frame.crs is None:
            raise ValueError("Every polygon layer needs a CRS")
        if not frame.geom_type.isin(["Polygon","MultiPolygon"]).all() or not frame.is_valid.all() or frame.is_empty.any():
            raise ValueError("Census layers must contain valid nonempty polygons")
        frame=frame.to_crs(crs)
        display=[];segments=[];area_sum=0.;parts=0
        for source_row,g in enumerate(frame.geometry):
            if not g.intersects(footprint):
                continue
            clipped=g.intersection(footprint)
            if clipped.area<=0:
                continue
            feature_id=f"L{index+1}-{source_row+1:06d}"
            polygons=[g] if g.geom_type=="Polygon" else list(g.geoms)
            rings=[]
            for p in polygons:
                for ring in [p.exterior,*p.interiors]:
                    coords=display_xy(ring.coords)
                    rings.append("M"+" L".join(f"{x},{y}" for x,y in coords)+" Z")
                    segments.append(np.asarray(ring.coords)[:,:2])
            anchor=display_xy([tuple(clipped.representative_point().coords)[0]])[0]
            boundaries=[round(v,2) for v in (min(p[0] for p in display_xy(box(*g.bounds).exterior.coords)),
                         min(p[1] for p in display_xy(box(*g.bounds).exterior.coords)),
                         max(p[0] for p in display_xy(box(*g.bounds).exterior.coords)),
                         max(p[1] for p in display_xy(box(*g.bounds).exterior.coords)))]
            display.append(dict(id=feature_id,path=" ".join(rings),area=round(clipped.area,4),
                                parts=len(polygons),anchor=anchor,bbox=boundaries))
            features.append(dict(site=site,layer=name,feature_id=feature_id,source_row_zero_based=source_row,
                                 polygon_parts=len(polygons),area_inside_image_m2=clipped.area,
                                 source=str(Path(path).resolve()),reference_status="prediction_only"))
            area_sum+=clipped.area;parts+=len(polygons)
        record=dict(site=site,layer=name,source_features=len(frame),plotted_polygon_features=len(display),
                    polygon_parts=parts,sum_polygon_area_inside_image_m2=area_sum,
                    area_note="Sum of individual areas, not union cover; overlaps can be counted twice.",
                    count_unit="Polygon feature rows, not independently confirmed biological logs.")
        stats.append(record)
        views.append(dict(name=name,features=display))
        ax=axes.flat[index]
        ax.imshow(rgb,extent=(extent.left,extent.right,extent.bottom,extent.top))
        ax.add_collection(LineCollection(segments,colors="#ff352f",linewidths=.32))
        ax.set_xlim(extent.left,extent.right);ax.set_ylim(extent.bottom,extent.top)
        ax.set_title(f"{name}: {len(display):,} polygon features",fontsize=12)
        ax.set_axis_off()
    for ax in list(axes.flat)[len(layers):]:ax.set_axis_off()
    fig.suptitle(f"{site} | polygon census on original RGB\nCounts describe detections / split pieces; accuracy requires independent reference logs.",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(out/"polygon_counts.png",dpi=160)
    plt.close(fig)
    pd.DataFrame(stats).to_csv(out/"polygon_counts.csv",index=False)
    pd.DataFrame(features).to_csv(out/"polygon_features.csv",index=False)
    metadata=dict(site=site,image=str(Path(image).resolve()),crs=str(crs),bounds=list(extent),display_size=[w,h],
                  layers={k:str(Path(v).resolve()) for k,v in layers.items()},counts=stats)
    (out/"polygon_census.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    _viewer(out,views,w,h,site)
    return stats


def _viewer(out,views,w,h,site):
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Polygon census</title><style>body{font:16px system-ui;margin:20px;background:#f5f7fa}button,select,input{font:inherit;margin:6px}#viewport{height:72vh;overflow:auto;background:#1e2530}svg{display:block}path{stroke:#ff3838;stroke-width:1.2;fill:transparent;vector-effect:non-scaling-stroke;cursor:pointer}path:hover,path.selected{stroke:#00ffff;fill:#00ffff33;stroke-width:2.2}text{fill:white;stroke:black;stroke-width:2;paint-order:stroke;font:12px monospace;pointer-events:none}#selected{background:white;padding:10px;min-height:28px}h1{font-size:24px}.note{background:#fff0d8;padding:12px}</style>
<h1>__SITE__: plot polygons and count features</h1>
<p class="note">These are prediction counts. CNN chambers and fragments are not automatically individual logs. TP/FP/FN require independent reference objects and one-to-one matching; object TN has no natural definition. Click an outline to inspect its ID and area.</p>
<p>Layer <select id="layer"></select><label>Zoom <input id="zoom" type="range" min="0.4" max="5" value="1" step="0.1"></label><label><input id="visible" type="checkbox" checked>Outlines</label><label><input id="ids" type="checkbox">IDs (zoom in)</label><button id="count">Count in current view</button></p>
<p id="total"></p><p id="selected">No feature selected.</p><div id="viewport"><svg id="map" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 __WIDTH__ __HEIGHT__"><image href="original_display.png" width="__WIDTH__" height="__HEIGHT__"/><g id="polygons"></g><g id="labels"></g></svg></div>
<p><a href="polygon_counts.csv">Layer counts CSV</a> · <a href="polygon_features.csv">Feature IDs and areas CSV</a> · <a href="polygon_counts.png">Four-panel figure</a></p>
<script>const data=__DATA__,w=__WIDTH__,h=__HEIGHT__;const ns='http://www.w3.org/2000/svg';const layer=document.getElementById('layer'),map=document.getElementById('map'),polygons=document.getElementById('polygons'),labels=document.getElementById('labels'),viewport=document.getElementById('viewport');
data.forEach((x,i)=>{const o=document.createElement('option');o.value=i;o.textContent=x.name;layer.append(o);});
function fit(){const scale=+document.getElementById('zoom').value;map.style.width=(w*scale)+'px';map.style.height=(h*scale)+'px';}
function draw(){polygons.replaceChildren();labels.replaceChildren();const d=data[+layer.value];document.getElementById('total').textContent=d.name+': '+d.features.length.toLocaleString()+' plotted polygon features';document.getElementById('selected').textContent='No feature selected.';d.features.forEach(f=>{const p=document.createElementNS(ns,'path');p.setAttribute('d',f.path);p.onclick=()=>{polygons.querySelector('.selected')?.classList.remove('selected');p.classList.add('selected');document.getElementById('selected').textContent=f.id+' | '+f.area+' m² inside image | '+f.parts+' polygon part(s)';};polygons.append(p);if(document.getElementById('ids').checked){const t=document.createElementNS(ns,'text');t.setAttribute('x',f.anchor[0]);t.setAttribute('y',f.anchor[1]);t.textContent=f.id;labels.append(t);}});toggle();}
function toggle(){polygons.style.display=document.getElementById('visible').checked?'':'none';labels.style.display=document.getElementById('visible').checked?'':'none';}
document.getElementById('count').onclick=()=>{const z=+document.getElementById('zoom').value,x0=viewport.scrollLeft/z,y0=viewport.scrollTop/z,x1=x0+viewport.clientWidth/z,y1=y0+viewport.clientHeight/z;const n=data[+layer.value].features.filter(f=>{const b=f.bbox;return b[2]>=x0&&b[0]<=x1&&b[3]>=y0&&b[1]<=y1;}).length;document.getElementById('selected').textContent=n+' feature bounding boxes intersect the current viewport. This is a visual subset count, not an accuracy metric.';};
layer.onchange=draw;document.getElementById('ids').onchange=draw;document.getElementById('visible').onchange=toggle;document.getElementById('zoom').oninput=fit;fit();draw();</script></html>'''
    page=page.replace("__WIDTH__",str(w)).replace("__HEIGHT__",str(h))
    page=page.replace("__SITE__",html.escape(site)).replace("__DATA__",json.dumps(views,separators=(",",":")).replace("</","<\\/"))
    (out/"polygons.html").write_text(page,encoding="utf-8")
