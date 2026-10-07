from __future__ import annotations

import csv
import json
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import rasterio
from rasterio.merge import merge as rio_merge

from deadwoodai import __version__
from deadwoodai.pipeline import predict


RASTER_SUFFIXES = {".tif", ".tiff"}


def _set_naip_band_metadata(path: Path) -> None:
    from rasterio.enums import ColorInterp
    with rasterio.open(Path(path), "r+") as dst:
        if dst.count < 4:
            return
        dst.colorinterp = (
            ColorInterp.red, ColorInterp.green, ColorInterp.blue,
            ColorInterp.undefined,
        ) + tuple(ColorInterp.undefined for _ in range(dst.count - 4))
        for band,name in enumerate(("Red","Green","Blue","NIR"),start=1):
            dst.set_band_description(band,name)
        dst.update_tags(spectral_source="NAIP",rgb_bands="1,2,3",nir_band="4")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return value or "acquisition"


def _date_from_text(text: str) -> tuple[Optional[str], Optional[int], str]:
    """
    Extract temporal precision without inventing information.

    Returns:
        date_label, year, precision
    """
    # YYYY-MM-DD / YYYY_MM_DD / YYYYMMDD
    patterns = [
        r"(?<!\d)((?:19|20)\d{2})[-_](\d{2})[-_](\d{2})(?!\d)",
        r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)",
    ]

    for pat in patterns:
        m = re.search(pat, text)
        if m:
            y, mo, d = map(int, m.groups())
            try:
                dt = datetime(y, mo, d)
            except ValueError:
                continue
            return dt.strftime("%Y-%m-%d"), y, "day"

    # YYYY-MM
    m = re.search(r"(?<!\d)((?:19|20)\d{2})[-_](\d{2})(?!\d)", text)
    if m:
        y, mo = map(int, m.groups())
        if 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}", y, "month"

    # YYYY only
    m = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", text)
    if m:
        y = int(m.group(1))
        return str(y), y, "year"

    return None, None, "unknown"


def inspect_raster(path: Path) -> dict:
    path = Path(path).expanduser().resolve()

    with rasterio.open(path) as ds:
        if ds.crs is None:
            raise ValueError(f"Raster has no CRS: {path}")

        rx = abs(float(ds.transform.a))
        ry = abs(float(ds.transform.e))

        return {
            "path": str(path),
            "crs": str(ds.crs),
            "width": int(ds.width),
            "height": int(ds.height),
            "bands": int(ds.count),
            "dtype": str(ds.dtypes[0]),
            "resolution_x": rx,
            "resolution_y": ry,
            "gsd_m": (rx + ry) / 2.0,
            "bounds": [
                float(ds.bounds.left),
                float(ds.bounds.bottom),
                float(ds.bounds.right),
                float(ds.bounds.top),
            ],
        }


def discover_folder(input_folder: Path) -> dict:
    """
    Build a conservative temporal manifest from a folder.

    Important:
    - A directory containing multiple GeoTIFFs is treated as one acquisition
      only when its directory/name supplies one common temporal label.
    - Different date-bearing directories remain separate acquisitions.
    - We never invent acquisition dates.
    """
    root = Path(input_folder).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(root)

    rasters = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in RASTER_SUFFIXES
    )

    if not rasters:
        raise ValueError(f"No GeoTIFF imagery found under: {root}")

    groups: dict[str, dict] = {}

    for p in rasters:
        rel = p.relative_to(root)

        # Prefer immediate parent temporal label, then filename/path.
        candidates = [
            p.parent.name,
            p.stem,
            str(rel),
        ]

        date_label = None
        year = None
        precision = "unknown"

        for candidate in candidates:
            date_label, year, precision = _date_from_text(candidate)
            if date_label:
                break

        # Unknown dates are kept independent rather than falsely mosaicked.
        if date_label:
            key = f"{date_label}"
        else:
            key = f"unknown__{rel.as_posix()}"

        g = groups.setdefault(
            key,
            {
                "id": _safe_name(key),
                "date": date_label,
                "year": year,
                "temporal_precision": precision,
                "source": "local",
                "images": [],
                "status": "pending",
            },
        )

        g["images"].append(str(p))

    acquisitions = sorted(
        groups.values(),
        key=lambda x: (
            x["year"] if x["year"] is not None else 9999,
            x["date"] or "",
            x["id"],
        ),
    )

    for i, acq in enumerate(acquisitions, 1):
        acq["sequence"] = i
        acq["n_source_images"] = len(acq["images"])

    return {
        "schema_version": 1,
        "deadwoodai_version": __version__,
        "created_utc": _utcnow(),
        "source_type": "local",
        "input_root": str(root),
        "acquisitions": acquisitions,
    }


def save_manifest(manifest: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def load_manifest(path: Path) -> dict:
    path = Path(path).expanduser().resolve()
    obj = json.loads(path.read_text(encoding="utf-8"))

    if "acquisitions" not in obj or not isinstance(obj["acquisitions"], list):
        raise ValueError("Temporal manifest must contain an 'acquisitions' list.")

    return obj


def _validate_sources(paths: list[Path]) -> None:
    if not paths:
        raise ValueError("Acquisition has no source imagery.")

    for p in paths:
        if not p.exists():
            raise FileNotFoundError(p)



def prepare_naip_acquisition(
    acq: dict,
    out_dir: Path,
    *,
    aoi_path: Path,
) -> Path:
    """
    Materialize one NAIP temporal acquisition.

    Stable STAC item IDs in the temporal manifest are authoritative.
    Asset URLs are resolved and signed again at processing time so an
    old/resumed temporal project does not depend on expired SAS URLs.

    Multiple source tiles belonging to THIS acquisition may be spatially
    mosaicked. Different acquisition dates never enter this function
    together.
    """
    import planetary_computer
    from pystac_client import Client

    from deadwoodai.acquire.naip_download import (
        NAIP_COLLECTION,
        NAIP_STAC_URL,
        _clip_mosaic_array_to_aoi_and_write,
        _merge_tiles_to_memory,
        read_aoi_any,
    )

    out_dir = Path(out_dir)
    imagery_dir = out_dir / "imagery"
    imagery_dir.mkdir(parents=True, exist_ok=True)

    output = imagery_dir / "input.tif"

    items_meta = acq.get("items") or []
    item_ids = [
        str(x["stac_id"])
        for x in items_meta
        if x.get("stac_id")
    ]

    if not item_ids:
        raise ValueError(
            f"NAIP acquisition {acq.get('id')} has no stable STAC item IDs."
        )

    print(
        f"[NAIP] Resolving {len(item_ids)} source item(s) "
        f"for {acq.get('date') or acq.get('id')}"
    )

    stac = Client.open(NAIP_STAC_URL)

    search = stac.search(
        collections=[NAIP_COLLECTION],
        ids=item_ids,
        max_items=max(len(item_ids), 1),
    )

    found = list(search.items())

    by_id = {str(item.id): item for item in found}

    missing = [item_id for item_id in item_ids if item_id not in by_id]

    if missing:
        raise RuntimeError(
            "Could not re-resolve NAIP STAC item(s): "
            + ", ".join(missing)
        )

    hrefs = []

    # Preserve manifest item order for deterministic processing.
    for item_id in item_ids:
        item = planetary_computer.sign(by_id[item_id])

        if "image" not in item.assets:
            raise RuntimeError(
                f"NAIP STAC item has no 'image' asset: {item_id}"
            )

        hrefs.append(item.assets["image"].href)

    aoi = read_aoi_any(aoi_path=aoi_path)

    # IMPORTANT:
    # This is the previously validated AOI-bounded remote COG path.
    mosaic, profile = _merge_tiles_to_memory(
        hrefs,
        aoi_gs_4326=aoi,
    )

    _clip_mosaic_array_to_aoi_and_write(
        mosaic,
        profile,
        output,
        aoi,
        compress="deflate",
        all_touched=True,
    )
    _set_naip_band_metadata(output)

    return output


def prepare_acquisition(
    acq: dict,
    out_dir: Path,
    *,
    aoi_path: Optional[Path] = None,
) -> Path:
    """
    Produce exactly one GeoTIFF for one temporal acquisition.

    One input image -> copy.
    Multiple compatible tiles -> rasterio mosaic.
    """
    if acq.get("source") == "naip":
        if aoi_path is None:
            raise ValueError(
                "NAIP acquisition preparation requires an AOI path."
            )

        return prepare_naip_acquisition(
            acq,
            out_dir,
            aoi_path=Path(aoi_path),
        )

    paths = [Path(p).expanduser().resolve() for p in acq["images"]]
    _validate_sources(paths)

    imagery_dir = Path(out_dir) / "imagery"
    imagery_dir.mkdir(parents=True, exist_ok=True)

    output = imagery_dir / "input.tif"

    if len(paths) == 1:
        if paths[0] != output:
            shutil.copy2(paths[0], output)
        return output

    datasets = [rasterio.open(p) for p in paths]

    try:
        base = datasets[0]

        for ds in datasets[1:]:
            if ds.crs != base.crs:
                raise ValueError(
                    f"Acquisition {acq['id']} contains mixed CRS rasters: "
                    f"{base.crs} vs {ds.crs}"
                )

            if ds.count != base.count:
                raise ValueError(
                    f"Acquisition {acq['id']} contains mixed band counts."
                )

        mosaic, transform = rio_merge(datasets)

        profile = base.profile.copy()
        profile.update(
            driver="GTiff",
            width=mosaic.shape[2],
            height=mosaic.shape[1],
            count=mosaic.shape[0],
            transform=transform,
            compress="deflate",
            tiled=True,
            BIGTIFF="IF_SAFER",
        )

        # Avoid invalid tile dimensions for tiny rasters.
        if mosaic.shape[1] >= 16 and mosaic.shape[2] >= 16:
            profile["blockxsize"] = min(512, (mosaic.shape[2] // 16) * 16)
            profile["blockysize"] = min(512, (mosaic.shape[1] // 16) * 16)

        with rasterio.open(output, "w", **profile) as dst:
            dst.write(mosaic)

        return output

    finally:
        for ds in datasets:
            ds.close()


def _read_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def summarize_acquisition(acq: dict, run_dir: Path, input_tif: Path) -> dict:
    info = inspect_raster(input_tif)

    result = {
        "acquisition_id": acq["id"],
        "sequence": acq.get("sequence"),
        "date": acq.get("date"),
        "year": acq.get("year"),
        "temporal_precision": acq.get("temporal_precision"),
        "source": acq.get("source", "local"),
        "n_source_images": len(acq.get("images", [])),
        "gsd_m": info["gsd_m"],
        "width_px": info["width"],
        "height_px": info["height"],
        "bands": info["bands"],
    }

    cwd = _read_csv_if_exists(
        run_dir / "analysis" / "cwd_indicators" / "cwd_summary.csv"
    )

    # Preserve CWD summary rows in JSON-compatible form; aggregation of
    # numeric columns happens below across acquisitions.
    if cwd is not None:
        result["cwd_summary"] = cwd.to_dict(orient="records")
    else:
        result["cwd_summary"] = []

    return result


def _write_temporal_outputs(results: list[dict], out_root: Path) -> None:
    temporal = out_root / "timeseries"
    temporal.mkdir(parents=True, exist_ok=True)

    basic_rows = []

    for r in results:
        row = {k: v for k, v in r.items() if k != "cwd_summary"}

        cwd_rows = r.get("cwd_summary") or []

        # Prefer the centerline summary for temporal structural indicators.
        chosen = None
        for x in cwd_rows:
            layer = str(x.get("layer", ""))
            if layer == "logs_centerlines":
                chosen = x
                break

        if chosen is None and cwd_rows:
            chosen = cwd_rows[-1]

        if chosen:
            for k, v in chosen.items():
                if k == "layer":
                    continue
                row[f"cwd_{k}"] = v

        basic_rows.append(row)

    df = pd.DataFrame(basic_rows)
    df.to_csv(temporal / "acquisition_summary.csv", index=False)

    # Long-form CWD table preserves every analysis layer.
    long_rows = []
    for r in results:
        for cwd in r.get("cwd_summary") or []:
            row = {
                "acquisition_id": r["acquisition_id"],
                "date": r.get("date"),
                "year": r.get("year"),
                "gsd_m": r.get("gsd_m"),
            }
            row.update(cwd)
            long_rows.append(row)

    pd.DataFrame(long_rows).to_csv(
        temporal / "cwd_summary_timeseries.csv",
        index=False,
    )

    # Generic numeric temporal plots.
    if not df.empty:
        import matplotlib.pyplot as plt

        x = (
            df["date"].fillna(df["year"].astype("Int64").astype(str))
            if "date" in df.columns
            else df["acquisition_id"]
        )

        numeric = [
            c for c in df.columns
            if c.startswith("cwd_")
            and pd.api.types.is_numeric_dtype(df[c])
        ]

        figures = temporal / "figures"
        figures.mkdir(exist_ok=True)

        for col in numeric:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().sum() < 2:
                continue

            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(range(len(df)), values, marker="o")
            ax.set_xticks(range(len(df)))
            ax.set_xticklabels(x.astype(str), rotation=45, ha="right")
            ax.set_xlabel("Acquisition")
            ax.set_ylabel(col)
            ax.set_title(col.replace("cwd_", "").replace("_", " "))
            fig.tight_layout()
            fig.savefig(figures / f"{col}.png", dpi=220)
            plt.close(fig)



def discover_naip_manifest(
    *,
    aoi_path: Path,
    year_min: int,
    year_max: int,
    max_items: int = 500,
) -> dict:
    """
    Discover every distinct NAIP acquisition intersecting an AOI and
    translate the NAIP catalog into the common DeadwoodAI temporal schema.

    Discovery only: no imagery is downloaded here.
    """
    from deadwoodai.acquire.naip_download import (
        read_aoi_any,
        discover_naip_acquisitions,
    )

    aoi_path = Path(aoi_path).expanduser().resolve()

    if not aoi_path.exists():
        raise FileNotFoundError(aoi_path)

    if year_max < year_min:
        raise ValueError("year_max must be >= year_min")

    aoi = read_aoi_any(aoi_path=aoi_path)

    discovered = discover_naip_acquisitions(
        aoi,
        year_min=year_min,
        year_max=year_max,
        max_items=max_items,
    )

    acquisitions = []

    for i, src in enumerate(discovered, 1):
        date_label = src.get("date")
        year = src.get("year")
        gsd = src.get("gsd_m")

        temporal_precision = "unknown"
        if date_label:
            if len(str(date_label)) >= 10:
                temporal_precision = "day"
            elif len(str(date_label)) >= 7:
                temporal_precision = "month"
            elif len(str(date_label)) >= 4:
                temporal_precision = "year"

        # Stable project-side identifier.
        # A/B/C remains display metadata only.
        if date_label:
            base_id = str(date_label)
        elif year is not None:
            base_id = str(year)
        else:
            base_id = f"acquisition_{i:03d}"

        if isinstance(gsd, (int, float)):
            base_id += f"_{float(gsd):.2f}m"

        items = []

        for tile in src.get("tiles", []):
            items.append(
                {
                    "stac_id": tile.item_id,
                    "year": tile.year,
                    "date": tile.date_label,
                    "datetime": tile.datetime_iso,
                    "gsd_m": tile.gsd_m,
                    # Signed href is runtime information, not identity.
                    "href": tile.href,
                }
            )

        acquisitions.append(
            {
                "id": _safe_name(base_id),
                "sequence": i,
                "option": src.get("option"),
                "date": date_label,
                "datetime": src.get("datetime"),
                "year": year,
                "temporal_precision": temporal_precision,
                "source": "naip",
                "gsd_m": gsd,
                "n_source_images": len(items),
                "items": items,
                "images": [],
                "status": "discovered",
            }
        )

    return {
        "schema_version": 1,
        "deadwoodai_version": __version__,
        "created_utc": _utcnow(),
        "source_type": "naip",
        "aoi_path": str(aoi_path),
        "year_min": int(year_min),
        "year_max": int(year_max),
        "n_acquisitions": len(acquisitions),
        "status": "discovered",
        "acquisitions": acquisitions,
    }


def print_temporal_catalog(manifest: dict) -> None:
    acquisitions = manifest.get("acquisitions", [])

    print()
    print("DeadwoodAI temporal acquisition catalog")
    print()

    if not acquisitions:
        print("No imagery found for the requested period.")
        return

    print(
        f"{'Opt':<5} "
        f"{'Date':<12} "
        f"{'GSD':>9} "
        f"{'Sources':>8} "
        f"{'Source':>8}"
    )
    print("-" * 48)

    for acq in acquisitions:
        gsd = acq.get("gsd_m")

        gsd_text = (
            f"{float(gsd):.2f} m"
            if isinstance(gsd, (int, float))
            else "unknown"
        )

        print(
            f"{str(acq.get('option') or '-'):5} "
            f"{str(acq.get('date') or 'unknown'):12} "
            f"{gsd_text:>9} "
            f"{int(acq.get('n_source_images', 0)):8d} "
            f"{str(acq.get('source') or ''):>8}"
        )


def run_timeseries(
    *,
    output: Path,
    input_folder: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    device: str = "auto",
    points_per_batch: Optional[int] = None,
    resume: bool = True,
    run_analysis: bool = True,
) -> dict:
    out_root = Path(output).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if (input_folder is None) == (manifest_path is None):
        raise ValueError(
            "Provide exactly one of input_folder or manifest_path."
        )

    if manifest_path is not None:
        manifest = load_manifest(manifest_path)
    else:
        manifest = discover_folder(Path(input_folder))

    working_manifest = out_root / "timeseries_manifest.json"
    save_manifest(manifest, working_manifest)

    results = []

    acquisitions = manifest["acquisitions"]

    for idx, acq in enumerate(acquisitions, 1):
        acq_id = _safe_name(
            acq.get("id")
            or acq.get("date")
            or f"acquisition_{idx:03d}"
        )

        acq["id"] = acq_id
        acq["sequence"] = idx

        run_dir = out_root / "acquisitions" / acq_id
        done_marker = run_dir / ".complete.json"

        print()
        print("=" * 72)
        print(
            f"TEMPORAL ACQUISITION {idx}/{len(acquisitions)}: "
            f"{acq_id}"
        )
        print("=" * 72)

        if resume and done_marker.exists():
            print(f"[RESUME] Already complete: {acq_id}")
            saved = json.loads(done_marker.read_text(encoding="utf-8"))
            results.append(saved["summary"])
            acq["status"] = "complete"
            continue

        acq["status"] = "running"
        acq["started_utc"] = _utcnow()
        save_manifest(manifest, working_manifest)

        t0 = time.perf_counter()

        try:
            manifest_aoi = manifest.get("aoi_path")

            input_tif = prepare_acquisition(
                acq,
                run_dir,
                aoi_path=(
                    Path(manifest_aoi)
                    if manifest_aoi
                    else None
                ),
            )

            # Record the durable local raster used by DeadwoodAI.
            acq["prepared_image"] = str(input_tif)

            processing_dir = run_dir / "processing"

            prediction = predict(
                input_tif=input_tif,
                out_dir=processing_dir,
                device=device,
                points_per_batch=points_per_batch,
                run_analysis=run_analysis,
            )

            summary = summarize_acquisition(
                acq,
                processing_dir,
                input_tif,
            )

            summary["runtime_s"] = time.perf_counter() - t0
            summary["processing_manifest"] = str(
                processing_dir / "processing_manifest.json"
            )
            summary["processing_status"] = prediction.get("status", "complete")
            summary["sam_candidates"] = int(prediction.get("sam_candidates", 0))
            summary["zero_detections"] = bool(prediction.get("zero_detections", False))

            done_marker.parent.mkdir(parents=True, exist_ok=True)
            done_marker.write_text(
                json.dumps(
                    {
                        "completed_utc": _utcnow(),
                        "summary": summary,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            results.append(summary)

            acq["status"] = summary["processing_status"]
            acq["completed_utc"] = _utcnow()
            acq["runtime_s"] = summary["runtime_s"]

        except Exception as exc:
            acq["status"] = "failed"
            acq["error"] = f"{type(exc).__name__}: {exc}"
            save_manifest(manifest, working_manifest)
            raise

        save_manifest(manifest, working_manifest)

    _write_temporal_outputs(results, out_root)

    manifest["completed_utc"] = _utcnow()
    manifest["status"] = "complete"
    manifest["n_completed"] = len(results)
    save_manifest(manifest, working_manifest)

    return manifest
