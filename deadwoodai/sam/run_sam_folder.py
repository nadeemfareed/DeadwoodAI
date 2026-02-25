from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from deadwoodai.utils.state import get_last_imagery_path, set_last_imagery_path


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


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run SAM segmentation on one image or a folder (batch). Uses remembered last imagery path if not provided."
    )

    ap.add_argument("--in_tif", default=None, help="Single input GeoTIFF")
    ap.add_argument("--in_dir", default=None, help="Folder containing GeoTIFF(s)")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subfolders (when using --in_dir)")

    ap.add_argument("--out_dir", default=None, help="Output folder for masks/outputs. Default: <in_dir>/sam_out")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--confirm", action="store_true", help="Require explicit confirmation before processing")
    ap.add_argument("--yes", action="store_true", help="Skip interactive confirmation (non-interactive runs)")

    # Pass-through SAM config parameters (adapt to your existing SAM runner)
    ap.add_argument("--config", default=None, help="YAML config path (sam_amg.yaml etc.)")
    ap.add_argument("--device", default=None, help="cuda/cpu/auto (optional override)")

    args = ap.parse_args(argv)

    # Resolve input source
    in_tif = Path(args.in_tif).resolve() if args.in_tif else None
    in_dir = Path(args.in_dir).resolve() if args.in_dir else None

    # If neither given, try memory
    if in_tif is None and in_dir is None:
        last = get_last_imagery_path()
        if last:
            p = Path(last)
            if p.is_file():
                in_tif = p.resolve()
            elif p.is_dir():
                in_dir = p.resolve()

    if in_tif is None and in_dir is None:
        print("[ERROR] Provide --in_tif or --in_dir (or run acquire/pre first so last_imagery_path exists).")
        return 2

    # Build file list
    if in_tif is not None:
        if not in_tif.exists():
            print(f"[ERROR] Missing file: {in_tif}")
            return 2
        files = [in_tif]
        base_dir = in_tif.parent
    else:
        if not in_dir.exists():
            print(f"[ERROR] Missing folder: {in_dir}")
            return 2
        files = _list_tifs(in_dir, args.recursive)
        if not files:
            print(f"[ERROR] No GeoTIFFs found in: {in_dir}")
            return 2
        base_dir = in_dir

    # Output directory default
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (base_dir / "sam_out").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Show resolved paths
    print("\nResolved inputs:")
    print(f"  base_dir : {base_dir}")
    print(f"  out_dir  : {out_dir}")
    print(f"  n_files  : {len(files)}")
    print(f"  first    : {files[0]}")
    print(f"  last     : {files[-1]}")

    # Save memory so next run starts here
    set_last_imagery_path(str(base_dir))

    # Confirmation
    if args.confirm and not args.yes:
        ok = _confirm("\nProceed with SAM processing? (y/n): ")
        if not ok:
            print("Aborted.")
            return 1

    # Import your existing SAM runner here
    # NOTE: adapt this import to whatever you already have in deadwoodai/sam/
    try:
        from deadwoodai.sam.run_sam_amg import run_sam_amg  # <-- CHANGE if your function name differs
    except Exception as e:
        print("[ERROR] Could not import SAM runner. Edit run_sam_folder.py to import your SAM function.")
        print("Details:", e)
        return 2

    # Run batch
    print("\n=== SAM BATCH START ===")
    for tif in tqdm(files, desc="SAM", unit="image"):
        out_sub = out_dir / tif.stem
        out_sub.mkdir(parents=True, exist_ok=True)

        # Skip existing (simple rule: if output folder not empty)
        if (not args.overwrite) and any(out_sub.iterdir()):
            continue

        run_sam_amg(
            in_tif=str(tif),
            out_dir=str(out_sub),
            config_path=args.config,
            device=args.device,
        )

    print("=== SAM BATCH DONE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())