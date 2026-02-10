#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import sys

def must_exist(p: Path, label: str) -> Path:
    if not p.exists():
        raise FileNotFoundError(f"Missing {label}: {p}")
    return p

def main():
    ap = argparse.ArgumentParser(
        description="DeadwoodAI - robust runner for cwd_indicators.py (auto-resolves input paths)."
    )
    ap.add_argument("--in_dir", required=True, help="Folder containing logs_merged.shp, logs_merged_straightened.shp, logs_centerlines.shp")
    ap.add_argument("--out_dir", default=None, help="Output folder. Default: <in_dir>/cwd_indicators")
    ap.add_argument("--grid_cell_m", type=float, default=10.0)
    ap.add_argument("--no_ripley", action="store_true")
    ap.add_argument("--no_pdf", action="store_true")
    args = ap.parse_args()

    in_dir = Path(args.in_dir).expanduser().resolve()
    if not in_dir.exists():
        print(f"[ERROR] in_dir not found: {in_dir}", file=sys.stderr)
        sys.exit(2)

    logs_merged = must_exist(in_dir / "logs_merged.shp", "logs_merged.shp")
    logs_straight = must_exist(in_dir / "logs_merged_straightened.shp", "logs_merged_straightened.shp")
    logs_center = must_exist(in_dir / "logs_centerlines.shp", "logs_centerlines.shp")

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (in_dir / "cwd_indicators")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import your module
    from deadwoodai.post import cwd_indicators

    cwd_indicators.run(
        merged_poly=logs_merged,
        merged_straight_poly=logs_straight,
        centerlines=logs_center,
        out_dir=out_dir,
        grid_cell_m=float(args.grid_cell_m),
        ripley=not args.no_ripley,
        pdf=not args.no_pdf,
    )

    print("\nDONE. Outputs written to:", out_dir)
    print("  - cwd_summary.csv")
    print("  - cwd_metrics_<layer>.csv")
    print("  - *.png figures")
    if not args.no_pdf:
        print("  - cwd_report.pdf (if reportlab installed)")

if __name__ == "__main__":
    main()
