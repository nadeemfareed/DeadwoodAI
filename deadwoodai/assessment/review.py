"""Probability-sampled, georeferenced blind review packs; no automatic gold labels."""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds
from shapely.geometry import Point


def _rgb(src,x,y,side,size=256):
    window=from_bounds(x-side/2,y-side/2,x+side/2,y+side/2,transform=src.transform)
    data=src.read([1,2,3],window=window,out_shape=(3,size,size),boundless=True,
                  fill_value=0,resampling=Resampling.nearest).transpose(1,2,0)
    if data.dtype!=np.uint8:
        raise ValueError("Review imagery must be calibrated RGB uint8; do not silently stretch the reference")
    image=Image.fromarray(data)
    draw=ImageDraw.Draw(image)
    c=size/2
    for a,b in (((c-21,c),(c-9,c)),((c+9,c),(c+21,c)),((c,c-21),(c,c-9)),((c,c+9),(c,c+21))):
        draw.line([a,b],fill="white",width=4)
        draw.line([a,b],fill="#fa2850",width=2)
    return image


def prepare_review(manifest,output,*,per_stratum=2,tile_m=10.,seed=20261119):
    if per_stratum<1 or tile_m<=0:
        raise ValueError("Use positive sample count and tile size")
    source=Path(manifest).resolve()
    specification=json.loads(source.read_text())
    out=Path(output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    for name in ("blind","reveal","reference_templates","sheets"):
        (out/name).mkdir()
    rng=np.random.default_rng(seed)
    records=[]
    populations=[]
    site_lookup={}
    for site in specification["sites"]:
        site_lookup[site["site"]]=site
        with rasterio.open(site["strata_raster"]) as src:
            if src.crs is None or not src.crs.is_projected or not np.isclose(src.crs.linear_units_factor[1],1.):
                raise ValueError("Sampling grid must use a projected metre CRS")
            strata=src.read(1)
            valid=src.read_masks(1)>0
            pixel_area=abs(src.transform.a*src.transform.e-src.transform.b*src.transform.d)
            for group in range(4):
                eligible=np.flatnonzero(valid&(strata==group))
                count=min(per_stratum,len(eligible))
                populations.append(dict(site=site["site"],stratum=group,population_pixels=len(eligible),
                                        sampled_points=count,pixel_area_m2=pixel_area))
                if not count:
                    continue
                for flat in rng.choice(eligible,size=count,replace=False):
                    row,col=np.unravel_index(flat,strata.shape)
                    x,y=src.transform@(float(col)+.5,float(row)+.5)
                    records.append(dict(site=site["site"],site_role=site.get("site_role","unspecified"),
                        stratum=group,row=int(row),col=int(col),x=x,y=y,crs=str(src.crs),
                        population_pixels=len(eligible),sampled_in_stratum=count,
                        inclusion_probability=count/len(eligible),area_weight_m2=len(eligible)*pixel_area/count))
    rng.shuffle(records)
    for number,item in enumerate(records,1):
        item["sample_id"]=f"P{number:03d}"
        config=site_lookup[item["site"]]
        with rasterio.open(config["original_rgb"]) as src:
            if str(src.crs)!=item["crs"]:
                raise ValueError("Reference RGB and sampling grid CRS differ")
            a=_rgb(src,item["x"],item["y"],tile_m)
            b=_rgb(src,item["x"],item["y"],2.)
            canvas=Image.new("RGB",(512,286),"white")
            draw=ImageDraw.Draw(canvas)
            draw.text((9,7),f'{item["sample_id"]} | original {tile_m:g} m context / original 2 m detail',fill="black")
            canvas.paste(a,(0,30)); canvas.paste(b,(256,30))
            canvas.save(out/"blind"/(item["sample_id"]+".png"))
            window=from_bounds(item["x"]-tile_m/2,item["y"]-tile_m/2,
                               item["x"]+tile_m/2,item["y"]+tile_m/2,transform=src.transform)
            window=Window(int(np.floor(window.col_off)),int(np.floor(window.row_off)),
                          int(np.ceil(window.width))+1,int(np.ceil(window.height))+1)
            profile=dict(driver="GTiff",height=int(window.height),width=int(window.width),count=1,dtype="uint8",
                         crs=src.crs,transform=src.window_transform(window),nodata=255,compress="deflate")
            with rasterio.open(out/"reference_templates"/(item["sample_id"]+"_unknown.tif"),"w",**profile) as dst:
                dst.write(np.full((int(window.height),int(window.width)),255,np.uint8),1)
                dst.update_tags(reference_status="Unannotated. 255=unknown. Fill 0/1 only after independent review.")
        item["blind_image"]="blind/"+item["sample_id"]+".png"
        item["reveal_image"]="reveal/"+item["sample_id"]+".png"
    samples=pd.DataFrame(records)
    samples.to_csv(out/"sampling.csv",index=False)
    pd.DataFrame(populations).to_csv(out/"stratum_populations.csv",index=False)
    reviews=pd.DataFrame(dict(sample_id=samples.sample_id,ai_label="uncertain",ai_confidence="",
        ai_reason="",human_label="uncertain",human_reviewed=False,human_reviewer=""))
    reviews.to_csv(out/"reviews.csv",index=False)
    specification.update(random_seed=seed,tile_m=tile_m,points_per_stratum=per_stratum,
                         reference_policy="AI drafts are provisional; human scores require explicit named review.",
                         target_definition="Visible downed woody stems/logs. Unresolved edges, shadows, occlusion, and living/standing-branch ambiguity are uncertain.",
                         reference_unit="Physical point at the center of the open crosshair, not a whole crop.",
                         sampling_policy="Simple random pixels without replacement within each site/prediction stratum. Crop overlap is permitted; no biased rejection by spacing.",
                         uncertainty_policy="Unknown is neither background nor TN. Report reference coverage and abstention.")
    (out/"manifest.json").write_text(json.dumps(specification,indent=2),encoding="utf-8")
    for first in range(0,len(samples),8):
        sheet=Image.new("RGB",(1024,4*286),"#dddddd")
        for index,item in enumerate(records[first:first+8]):
            with Image.open(out/item["blind_image"]) as crop:
                sheet.paste(crop,((index%2)*512,(index//2)*286))
        sheet.save(out/"sheets"/f"blind_{first//8+1:02d}.png")
    for site,group in samples.groupby("site"):
        geo=gpd.GeoDataFrame(group,geometry=[Point(x,y) for x,y in zip(group.x,group.y)],crs=group.crs.iloc[0])
        geo.to_file(out/"sample_locations.gpkg",layer=site,driver="GPKG")
    write_review_html(out,records)
    return out


def write_review_html(output,records):
    """Offline review form. Exported human review requires an explicit user action."""
    # Prediction stratum, site and AI drafts are deliberately absent in the blind UI.
    items=[{key:row[key] for key in ("sample_id","blind_image","reveal_image")} for row in records]
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind deadwood review</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:0 20px;background:#f5f7fa}img{max-width:100%;image-rendering:pixelated}button,select,input{font:inherit;padding:8px;margin:7px}section{background:white;padding:16px;margin:15px 0;border:1px solid #ccc}.note{background:#fff0d8;padding:12px}</style>
<h1>Blind downed-wood point review</h1><p class="note">Classify the physical point inside the open crosshair using the original RGB. The entire crop does not receive one label. The target is visible downed woody stems/logs. Use uncertain for ambiguous edges, blur, shadow, occlusion, or living/standing branches whose status cannot be judged. AI drafts are not human ground truth.</p>
<p>Reviewer name <input id="reviewer" placeholder="Required for a confirmed human label"><button onclick="save()">Export human reviews JSON</button><input type="file" id="load" accept=".json"></p>
<p><button onclick="step(-1)">Previous</button><b id="title"></b><button onclick="step(1)">Next</button></p>
<section><img id="original"><p>Reference: <select id="label"><option value="uncertain">Uncertain / cannot judge</option><option value="wood">Visible downed wood</option><option value="background">Visible non-target surface</option></select><label><input type="checkbox" id="confirmed">I personally reviewed this point</label></p>
<p><button onclick="reveal()">Reveal enhancements and predictions after labelling</button></p><img id="overlay" hidden></section>
<p>Whole-mask templates are under reference_templates. They contain only 255=unknown; none is an annotated reference yet. Fill 0=background and 1=wood on an independent reviewed mask before running mask metrics.</p>
<script>const items=ITEMS; let i=0;const edits={};const label=document.getElementById('label'),confirmed=document.getElementById('confirmed');
function commit(){edits[items[i].sample_id]={sample_id:items[i].sample_id,human_label:label.value,human_reviewed:confirmed.checked,human_reviewer:document.getElementById('reviewer').value.trim()};}
function show(){const p=items[i],e=edits[p.sample_id]||{};document.getElementById('title').textContent=p.sample_id+' ('+(i+1)+'/'+items.length+')';document.getElementById('original').src=p.blind_image;label.value=e.human_label||'uncertain';confirmed.checked=e.human_reviewed===true;document.getElementById('overlay').hidden=true;}
function step(d){commit();i=Math.max(0,Math.min(items.length-1,i+d));show();}
function reveal(){if(!confirmed.checked){alert('Record your original-image judgment first. Uncertain is a valid judgment.');return;}commit();const img=document.getElementById('overlay');img.src=items[i].reveal_image;img.hidden=false;}
function save(){commit();const data=Object.values(edits);if(data.some(x=>x.human_reviewed&&!x.human_reviewer)){alert('Enter a reviewer name before confirming human labels.');return;}const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download='human_reviews.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);}
document.getElementById('load').onchange=async e=>{const data=JSON.parse(await e.target.files[0].text());for(const r of data){if(items.some(p=>p.sample_id===r.sample_id))edits[r.sample_id]=r;}show();};show();</script></html>'''
    page=page.replace("ITEMS",json.dumps(items).replace("</","<\\/"))
    (Path(output)/"review.html").write_text(page,encoding="utf-8")
