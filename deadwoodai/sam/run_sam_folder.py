from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import yaml
from tqdm import tqdm

from deadwoodai.utils.state import get_last_imagery_path, set_last_imagery_path
from deadwoodai.sam.profiles import get_sam_profile


def _list_tifs(in_dir: Path, recursive: bool) -> List[Path]:
    pats = ["*.tif", "*.tiff", "*.TIF", "*.TIFF"]
    files: List[Path] = []
    if recursive:
        for pat in pats:
            files.extend(in_dir.rglob(pat))
    else:
        for pat in pats:
            files.extend(in_dir.glob(pat))
    files = sorted({p.resolve() for p in files})
    return files


def _confirm(prompt: str) -> bool:
    ans = input(prompt).strip().lower()
    return ans in ("y", "yes")


def _resolve_input(args) -> tuple[List[Path], Path]:
    in_tif = Path(args.in_tif).resolve() if args.in_tif else None
    in_dir = Path(args.in_dir).resolve() if args.in_dir else None

    if in_tif is None and in_dir is None:
        last = get_last_imagery_path()
        if last:
            p = Path(last)
            if p.is_file():
                in_tif = p.resolve()
            elif p.is_dir():
                in_dir = p.resolve()

    if in_tif is None and in_dir is None:
        raise FileNotFoundError(
            "Provide --in_tif or --in_dir (or run acquire/pre first so last_imagery_path exists)."
        )

    if in_tif is not None:
        if not in_tif.exists():
            raise FileNotFoundError(f"Missing file: {in_tif}")
        return [in_tif], in_tif.parent

    if not in_dir.exists():
        raise FileNotFoundError(f"Missing folder: {in_dir}")

    files = _list_tifs(in_dir, args.recursive)
    if not files:
        raise FileNotFoundError(f"No GeoTIFFs found in: {in_dir}")

    return files, in_dir


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run SAM segmentation on one image or a folder (batch). Uses remembered last imagery path if not provided."
    )

    ap.add_argument("--in_tif", default=None, help="Single input GeoTIFF")
    ap.add_argument("--in_dir", default=None, help="Folder containing GeoTIFF(s)")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subfolders")

    ap.add_argument("--out_dir", default=None, help="Output folder. Default: <in_dir>/sam_out")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--confirm", action="store_true", help="Require confirmation before processing")
    ap.add_argument("--yes", action="store_true", help="Skip interactive confirmation")

    ap.add_argument("--config", default=None, help="Optional SAM YAML config. Defaults to the DeadwoodAI reference profile.")
    ap.add_argument("--device", default=None, help="Optional device override")

    args = ap.parse_args(argv)

    # Import the heavy geospatial/SAM runtime only when processing is invoked.
    from deadwoodai.sam.run_amg_geotiff import run_from_config

    try:
        files, base_dir = _resolve_input(args)
    except Exception as e:
        print(f"[ERROR] {e}")
        return 2

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (base_dir / "sam_out").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.config:
        cfg_path = Path(args.config).resolve()
        if not cfg_path.exists():
            print(f"[ERROR] Missing config: {cfg_path}")
            return 2

        with open(cfg_path, "r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f)
    else:
        base_cfg = get_sam_profile()

    print("\nResolved inputs:")
    print(f"  base_dir : {base_dir}")
    print(f"  out_dir  : {out_dir}")
    print(f"  n_files  : {len(files)}")
    print(f"  first    : {files[0]}")
    print(f"  last     : {files[-1]}")

    set_last_imagery_path(str(base_dir))

    if args.confirm and not args.yes:
        ok = _confirm("\nProceed with SAM processing? (y/n): ")
        if not ok:
            print("Aborted.")
            return 1

    print("\n=== SAM BATCH START ===")
    for tif in tqdm(files, desc="SAM", unit="image"):
        out_gpkg = out_dir / f"{tif.stem}_sam_segments.gpkg"

        if out_gpkg.exists() and (not args.overwrite):
            continue

        cfg = dict(base_cfg)
        cfg["input_tif"] = str(tif)
        cfg["out_gpkg"] = str(out_gpkg)
        if args.device:
            cfg["device"] = str(args.device)

        run_from_config(cfg)

    print("=== SAM BATCH DONE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())