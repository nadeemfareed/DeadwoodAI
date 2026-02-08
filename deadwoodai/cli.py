import argparse
from pathlib import Path

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="deadwoodai",
        description="DeadwoodAI: SAM inference + post-processing tools"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- sam ----
    sam = sub.add_parser("sam", help="Run SAM-based segmentation")
    sam.add_argument("--in", dest="inp", required=True, help="Input GeoTIFF path")
    sam.add_argument("--out", dest="out", required=True, help="Output directory")
    sam.add_argument("--amg", action="store_true", help="Use automatic mask generator (AMG)")

    # ---- post (RUNS YOUR PIPELINE) ----
    post = sub.add_parser("post", help="Run post-processing pipeline for SAM polygons")
    post.add_argument("--in", dest="inp", required=True, help="Input .gpkg or .shp")
    post.add_argument("--out_dir", required=True, help="Output directory")
    post.add_argument("--min_area", type=float, default=0.5, help="Min area (m^2)")
    post.add_argument("--min_elong", type=float, default=8.0, help="Min elongation")
    post.add_argument("--max_compact", type=float, default=0.25, help="Max compactness")
    post.add_argument("--min_lw", type=float, default=6.0, help="Min length/width ratio")
    post.add_argument("--primary_dup", type=float, default=0.90, help="Primary overlap ratio to merge")
    post.add_argument("--secondary_dup", type=float, default=0.70, help="Secondary overlap ratio to merge")
    post.add_argument("--secondary_dn", type=float, default=1.5, help="Secondary centroid distance norm threshold")
    post.add_argument("--straighten", action="store_true", help="Apply centerline straightening to merged logs")
    post.add_argument("--show_plots", action="store_true", help="Show plots interactively (also saves PNGs)")

    # ---- info ----
    info = sub.add_parser("info", help="Print package info")
    info.add_argument("--version", action="store_true", help="Print version and exit")

    return p

def main() -> int:
    p = build_parser()
    args = p.parse_args()

    if args.cmd == "info":
        import importlib.metadata
        if args.version:
            print(importlib.metadata.version("deadwoodai"))
            return 0
        print("DeadwoodAI installed OK")
        return 0

    if args.cmd == "post":
        from deadwoodai.post.postprocess_pipeline import Thresholds, run_pipeline
        th = Thresholds(
            min_area_m2=float(args.min_area),
            min_elong=float(args.min_elong),
            max_compact=float(args.max_compact) if args.max_compact is not None else None,
            min_lw_ratio=float(args.min_lw) if args.min_lw is not None else None,
        )
        run_pipeline(
            in_path=Path(args.inp),
            out_dir=Path(args.out_dir),
            th=th,
            primary_dup_ratio=float(args.primary_dup),
            secondary_dup_ratio=float(args.secondary_dup),
            secondary_dn_max=float(args.secondary_dn),
            do_straighten=bool(args.straighten),
            show_plots=bool(args.show_plots),
        )
        return 0

    if args.cmd == "sam":
        print(f"[sam] inp={args.inp} out={args.out} amg={args.amg}")
        print("NOTE: wire this to deadwoodai.sam.run_amg_geotiff next.")
        return 0

    p.error("Unknown command")
    return 2
