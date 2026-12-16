"""Optional assessment commands; no model inference is required to score labels."""
import json
from pathlib import Path


def add_parser(sub):
    root=sub.add_parser("assess",help="Prepare blind review packs and score independent references")
    commands=root.add_subparsers(dest="assessment_cmd",required=True)
    prepare=commands.add_parser("prepare",help="Probability-sample original imagery for blind visual review")
    prepare.add_argument("--manifest",type=Path,required=True)
    prepare.add_argument("--output",type=Path,required=True)
    prepare.add_argument("--per-stratum",type=int,default=2)
    prepare.add_argument("--tile-m",type=float,default=10.)
    prepare.add_argument("--seed",type=int,default=20261119)
    points=commands.add_parser("points",help="Score named human references or explicitly provisional AI drafts")
    points.add_argument("--samples",type=Path,required=True)
    points.add_argument("--predictions",type=Path,required=True)
    points.add_argument("--reviews",type=Path,required=True)
    points.add_argument("--reference-mode",choices=["human","ai"],default="human")
    points.add_argument("--output",type=Path,required=True)
    census=commands.add_parser("census",help="Plot polygons over original imagery and count feature rows")
    census.add_argument("--image",type=Path,required=True)
    census.add_argument("--layer",action="append",required=True,help="NAME=vector_path; repeat for each processing stage")
    census.add_argument("--output",type=Path,required=True)
    census.add_argument("--site",default="site")
    coverage=commands.add_parser("coverage",help="Summarize raw wood scores and local fragment connections")
    coverage.add_argument("--probability",type=Path,required=True)
    coverage.add_argument("--output",type=Path,required=True)
    coverage.add_argument("--analysis-grid-m",type=float,default=.25,
                          help="Approximate metric grid for neighborhood diagnostics only")
    coverage.add_argument("--threshold",type=float,default=.35)
    coverage.add_argument("--max-gap-m",type=float,default=2.)
    coverage.add_argument("--max-angle-deg",type=float,default=30.)
    compare=commands.add_parser("compare-coverage",help="Compare aligned cropped wood-score rasters")
    compare.add_argument("--raster",action="append",required=True,help="NAME=path, baseline first")
    compare.add_argument("--output",type=Path,required=True)
    compare.add_argument("--analysis-grid-m",type=float,default=.25)
    compare.add_argument("--max-gap-m",type=float,default=2.)
    compare.add_argument("--max-angle-deg",type=float,default=30.)
    for name in ("masks","objects"):
        score=commands.add_parser(name,help="Score independently annotated "+name)
        score.add_argument("--reference",type=Path,required=True)
        score.add_argument("--prediction",type=Path,required=True)
        score.add_argument("--output",type=Path,required=True)
        if name=="masks":
            score.add_argument("--threshold",type=float,default=.5)
            score.add_argument("--boundary-tolerance-m",type=float,default=.15)
        else:
            score.add_argument("--iou-threshold",type=float,default=.5)
    lines=commands.add_parser("lines",help="Score centerline proximity inside an annotated AOI")
    for flag in ("reference","prediction","aoi","output"):
        lines.add_argument("--"+flag,type=Path,required=True)
    lines.add_argument("--tolerance-m",type=float,default=.15)


def run(args):
    import pandas as pd
    from .metrics import score_points,score_masks,score_objects,score_centerlines
    if args.assessment_cmd=="compare-coverage":
        from .raster_coverage import compare_rasters
        named=[]
        for value in args.raster:
            name, sep, path=value.partition("=")
            if not sep or not name or not path:
                raise ValueError("Use NAME=path for each raster")
            named.append((name,Path(path)))
        result=compare_rasters(named,analysis_grid_m=args.analysis_grid_m,
                               max_gap_m=args.max_gap_m,max_angle_deg=args.max_angle_deg)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(str(args.output.resolve()))
        return 0
    if args.assessment_cmd=="coverage":
        from .raster_coverage import summarize_raster
        result=summarize_raster(args.probability,analysis_grid_m=args.analysis_grid_m,
                                threshold=args.threshold,max_gap_m=args.max_gap_m,
                                max_angle_deg=args.max_angle_deg)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(str(args.output.resolve()))
        return 0
    if args.assessment_cmd=="census":
        from .census import polygon_census
        layers={}
        for value in args.layer:
            name,separator,path=value.partition("=")
            if not separator or not name or not path or name in layers:
                raise ValueError("Use unique NAME=vector_path entries")
            layers[name]=Path(path)
        polygon_census(args.image,layers,args.output,site=args.site)
        print(str(args.output.resolve()))
        return 0
    if args.assessment_cmd=="prepare":
        from .review import prepare_review
        result=str(prepare_review(args.manifest,args.output,per_stratum=args.per_stratum,
                                  tile_m=args.tile_m,seed=args.seed))
        print(result)
        return 0
    if args.assessment_cmd=="points":
        reviews=(pd.read_json(args.reviews) if args.reviews.suffix.lower()==".json" else pd.read_csv(args.reviews))
        result=score_points(pd.read_csv(args.samples),pd.read_csv(args.predictions),reviews,reference_mode=args.reference_mode)
    elif args.assessment_cmd=="masks":
        result=score_masks(args.reference,args.prediction,threshold=args.threshold,boundary_tolerance_m=args.boundary_tolerance_m)
    elif args.assessment_cmd=="objects":
        result=score_objects(args.reference,args.prediction,iou_threshold=args.iou_threshold)
    else:
        result=score_centerlines(args.reference,args.prediction,args.aoi,tolerance_m=args.tolerance_m)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(str(args.output.resolve()))
    return 0
