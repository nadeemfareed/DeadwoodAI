from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.io import MemoryFile
from rasterio.merge import merge as rio_merge
from rasterio.mask import mask as rio_mask
from shapely.geometry import box, mapping
from shapely.ops import unary_union
from tqdm import tqdm

from deadwoodai.utils.state import set_last_imagery_path

# Optional enhancement step (works for NAIP + UAV)
try:
    from deadwoodai.pre.enhance_ortho import enhance_raster  # optional
except Exception:
    enhance_raster = None

NAIP_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
NAIP_COLLECTION = "naip"


# -------------------------
# Logging / stages
# -------------------------
def log_stage(msg: str) -> None:
    print(f"\n=== {msg} ===")


def log_info(msg: str) -> None:
    print(f"[INFO] {msg}")


def configure_warnings(quiet: bool = True) -> None:
    """
    Suppress the common "funky" warnings users don't want to see.
    Keep this targeted (don't hide real errors).
    """
    if not quiet:
        return

    # pystac_client deprecation noise
    warnings.filterwarnings(
        "ignore",
        message=r"get_items\(\) is deprecated.*",
        category=FutureWarning,
    )

    # xarray future warning about join default (seen in older mosaic approaches)
    warnings.filterwarnings(
        "ignore",
        message=r".*default value for join will change.*",
        category=FutureWarning,
    )

    # rioxarray chunking warning (older approach)
    warnings.filterwarnings(
        "ignore",
        message=r".*Supplying chunks as dimension-order tuples is deprecated.*",
        category=FutureWarning,
    )

    # dask performance warning spam (sometimes emitted by dependencies)
    try:
        from dask.array.core import PerformanceWarning  # type: ignore
        warnings.filterwarnings("ignore", category=PerformanceWarning)
    except Exception:
        pass

    # rasterio NotGeoreferencedWarning noise (sometimes from odd assets)
    try:
        from rasterio.errors import NotGeoreferencedWarning
        warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    except Exception:
        pass


# -------------------------
# Acquire root resolution
# -------------------------
def _find_repo_root(start: Path) -> Optional[Path]:
    cur = start.resolve()
    for _ in range(10):
        if (cur / "pyproject.toml").exists() or (cur / ".git").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def resolve_acquire_root(acquire_root: Optional[Union[str, Path]]) -> Path:
    """
    If acquire_root is provided, use it.
    Else, create <repo>/acquire by locating pyproject.toml or .git upward from CWD.
    """
    if acquire_root:
        root = Path(acquire_root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    repo = _find_repo_root(Path.cwd()) or Path.cwd().resolve()
    root = repo / "acquire"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_name(s: str) -> str:
    keep = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_"):
            keep.append(ch)
        elif ch.isspace():
            keep.append("_")
    out = "".join(keep).strip("_")
    return out[:80] if out else "aoi"


def _aoi_signature(geom_4326) -> str:
    wkt = geom_4326.wkt.encode("utf-8", errors="ignore")
    return hashlib.sha1(wkt).hexdigest()[:10]


# -------------------------
# AOI parsing
# -------------------------
def _aoi_from_bbox_str(bbox: str):
    parts = [p.strip() for p in bbox.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be 'minx,miny,maxx,maxy' in EPSG:4326")
    minx, miny, maxx, maxy = map(float, parts)
    if maxx <= minx or maxy <= miny:
        raise ValueError("Invalid bbox: maxx<=minx or maxy<=miny")
    return box(minx, miny, maxx, maxy)


def _read_kmz_to_temp_kml(kmz_path: Path) -> Path:
    with zipfile.ZipFile(kmz_path, "r") as z:
        kml_names = [n for n in z.namelist() if n.lower().endswith(".kml")]
        if not kml_names:
            raise ValueError(f"No .kml found inside {kmz_path}")
        data = z.read(kml_names[0])

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".kml")
    tmp.write(data)
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


def _aoi_from_vector(path: Path) -> gpd.GeoSeries:
    gdf = gpd.read_file(str(path))
    if gdf.empty:
        raise ValueError(f"AOI file has no features: {path}")
    geom = unary_union(gdf.geometry)
    if geom is None or geom.is_empty:
        raise ValueError(f"AOI geometry is empty after dissolve: {path}")
    return gpd.GeoSeries([geom], crs=gdf.crs)


def _aoi_from_csv(
    csv_path: Path,
    lon_col: Optional[str] = None,
    lat_col: Optional[str] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    csv_crs: str = "EPSG:4326",
    mode: str = "points_bbox",
) -> gpd.GeoSeries:
    # Read header once
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header row.")
        fields = [c.strip() for c in reader.fieldnames]

    def pick(cands: List[str]) -> Optional[str]:
        for c in cands:
            for f in fields:
                if f.lower() == c.lower():
                    return f
        return None

    lon_col = lon_col or pick(["lon", "longitude", "x"])
    lat_col = lat_col or pick(["lat", "latitude", "y"])
    if x_col and y_col:
        lon_col, lat_col = x_col, y_col

    if not lon_col or not lat_col:
        raise ValueError(
            f"Could not infer coordinate columns. Provide --lon_col/--lat_col or --x_col/--y_col. Found: {fields}"
        )

    pts = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                x = float(row[lon_col])
                y = float(row[lat_col])
            except Exception:
                continue
            pts.append((x, y))

    if len(pts) < 1:
        raise ValueError("No valid coordinate rows found in CSV.")

    import shapely.geometry as sg

    if mode == "points_bbox":
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        geom = box(min(xs), min(ys), max(xs), max(ys))
    elif mode == "points_hull":
        geom = sg.MultiPoint(pts).convex_hull
    elif mode == "polygon":
        if len(pts) < 3:
            raise ValueError("CSV polygon mode requires >= 3 points.")
        geom = sg.Polygon(pts)
        if not geom.is_valid:
            geom = geom.buffer(0)
    else:
        raise ValueError("csv_mode must be one of: points_bbox, points_hull, polygon")

    return gpd.GeoSeries([geom], crs=csv_crs)


def read_aoi_any(
    aoi_path: Optional[Union[str, Path]] = None,
    bbox: Optional[str] = None,
    *,
    lon_col: Optional[str] = None,
    lat_col: Optional[str] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    csv_crs: str = "EPSG:4326",
    csv_mode: str = "points_bbox",
) -> gpd.GeoSeries:
    if bbox:
        geom = _aoi_from_bbox_str(bbox)
        return gpd.GeoSeries([geom], crs="EPSG:4326")

    if not aoi_path:
        raise ValueError("Provide either --aoi_path or --bbox")

    path = Path(aoi_path)
    if not path.exists():
        raise FileNotFoundError(path)

    suf = path.suffix.lower()

    # Handle KMZ -> temp KML
    tmp_kml: Optional[Path] = None
    try:
        if suf == ".kmz":
            tmp_kml = _read_kmz_to_temp_kml(path)
            gs = _aoi_from_vector(tmp_kml)
        elif suf == ".kml":
            gs = _aoi_from_vector(path)
        elif suf == ".csv":
            gs = _aoi_from_csv(
                path,
                lon_col=lon_col,
                lat_col=lat_col,
                x_col=x_col,
                y_col=y_col,
                csv_crs=csv_crs,
                mode=csv_mode,
            )
        else:
            gs = _aoi_from_vector(path)

    finally:
        if tmp_kml is not None:
            try:
                tmp_kml.unlink(missing_ok=True)
            except Exception:
                pass

    if gs.crs is None:
        gs = gs.set_crs("EPSG:4326", allow_override=True)
    return gs.to_crs("EPSG:4326")


# -------------------------
# NAIP STAC helpers
# -------------------------
@dataclass
class NAIPItemInfo:
    item_id: str
    year: Optional[int]
    gsd_m: Optional[float]
    href: str


def _year_from_item(it) -> Optional[int]:
    y = it.properties.get("year", None)
    if isinstance(y, int):
        return y
    dt = it.datetime
    return dt.year if dt is not None else None


def _gsd_from_item(it) -> Optional[float]:
    gsd = it.properties.get("gsd", None)
    try:
        return float(gsd) if gsd is not None else None
    except Exception:
        return None


def _collect_item_infos(items: Iterable) -> List[NAIPItemInfo]:
    infos: List[NAIPItemInfo] = []
    for it in items:
        if "image" not in it.assets:
            continue
        infos.append(
            NAIPItemInfo(
                item_id=str(it.id),
                year=_year_from_item(it),
                gsd_m=_gsd_from_item(it),
                href=it.assets["image"].href,
            )
        )
    return infos


def _pick_items(
    infos: List[NAIPItemInfo],
    prefer: str = "best",
    target_gsd: Optional[float] = None,
    target_year: Optional[int] = None,
) -> List[NAIPItemInfo]:
    filtered = infos
    if target_year is not None:
        filtered = [x for x in filtered if x.year == target_year]
    if not filtered:
        return []

    def gsd_or_big(x: NAIPItemInfo) -> float:
        return x.gsd_m if isinstance(x.gsd_m, (int, float)) else 999.0

    filtered_sorted = sorted(filtered, key=gsd_or_big)

    if prefer == "all":
        return filtered_sorted

    if prefer == "best":
        best = filtered_sorted[0].gsd_m
        if best is None:
            return [filtered_sorted[0]]
        return [x for x in filtered_sorted if x.gsd_m == best]

    if prefer == "gsd":
        if target_gsd is None:
            raise ValueError("prefer='gsd' requires --target_gsd")
        gsds = sorted({x.gsd_m for x in filtered_sorted if x.gsd_m is not None})
        if not gsds:
            return [filtered_sorted[0]]
        closest = min(gsds, key=lambda g: abs(g - target_gsd))
        return [x for x in filtered_sorted if x.gsd_m == closest]

    raise ValueError(f"Unknown prefer mode: {prefer}")


def list_naip_availability(
    aoi_gs_4326: gpd.GeoSeries,
    year_min: int,
    year_max: int,
    max_items: int = 500,
) -> Dict[Tuple[Optional[int], Optional[float]], int]:
    aoi = aoi_gs_4326.iloc[0]
    stac = Client.open(NAIP_STAC_URL)
    dt = f"{year_min}-01-01/{year_max}-12-31"

    search = stac.search(
        collections=[NAIP_COLLECTION],
        intersects=mapping(aoi),
        datetime=dt,
        max_items=max_items,
    )

    items = list(search.items())
    if not items:
        return {}

    signed = [planetary_computer.sign(it) for it in items]
    infos = _collect_item_infos(signed)

    counts: Dict[Tuple[Optional[int], Optional[float]], int] = {}
    for inf in infos:
        key = (inf.year, inf.gsd_m)
        counts[key] = counts.get(key, 0) + 1
    return counts


# -------------------------
# Raster workflow (robust, no temp mosaic on disk)
# -------------------------
def _merge_tiles_to_memory(hrefs: List[str]) -> Tuple[np.ndarray, dict]:
    """
    Merge tile COGs into an in-memory mosaic array + a profile.
    """
    log_stage("MOSAICING (rasterio.merge -> memory)")
    t0 = time.time()

    datasets = []
    for href in tqdm(hrefs, desc="[NAIP] Opening tiles", unit="tile"):
        datasets.append(rasterio.open(href))

    try:
        mosaic, out_transform = rio_merge(datasets)

        base = datasets[0]
        profile = base.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "count": mosaic.shape[0],
                "transform": out_transform,
                "crs": base.crs,
                "compress": None,
                "tiled": True,
                "blockxsize": 512,
                "blockysize": 512,
                "BIGTIFF": "YES",
            }
        )

        log_info(f"Mosaic in memory: shape={mosaic.shape} dtype={mosaic.dtype}")
        log_info(f"Mosaic time: {time.time() - t0:.1f}s")
        return mosaic, profile

    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass


def _clip_mosaic_array_to_aoi_and_write(
    mosaic: np.ndarray,
    mosaic_profile: dict,
    out_tif: Path,
    aoi_gs_4326: gpd.GeoSeries,
    *,
    compress: str = "deflate",
    all_touched: bool = True,
) -> Path:
    """
    Clip the in-memory mosaic using rasterio.mask on a MemoryFile dataset,
    then write the clipped GeoTIFF to disk with band progress.
    """
    log_stage("CLIPPING + WRITING (memory -> disk)")
    t0 = time.time()

    mem_profile = mosaic_profile.copy()
    mem_profile.update({"compress": None})

    with MemoryFile() as memfile:
        with memfile.open(**mem_profile) as memdst:
            memdst.write(mosaic)

            aoi_proj = aoi_gs_4326.to_crs(memdst.crs).iloc[0]
            out_image, out_transform = rio_mask(
                memdst,
                [mapping(aoi_proj)],
                crop=True,
                all_touched=all_touched,
                filled=True,
            )

    out_profile = mosaic_profile.copy()
    out_profile.update(
        {
            "driver": "GTiff",
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "count": out_image.shape[0],
            "transform": out_transform,
            "compress": compress,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "BIGTIFF": "YES",
        }
    )

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_tif, "w", **out_profile) as dst:
        for b in tqdm(range(1, out_image.shape[0] + 1), desc="[NAIP] Writing bands", unit="band"):
            dst.write(out_image[b - 1], b)

    log_info(f"Wrote: {out_tif}")
    log_info(f"Clip+write time: {time.time() - t0:.1f}s")
    return out_tif


def _write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def download_naip_to_acquire(
    *,
    aoi_path: Optional[Union[str, Path]] = None,
    bbox: Optional[str] = None,
    year_min: int = 2018,
    year_max: int = 2025,
    prefer: str = "best",
    target_gsd: Optional[float] = None,
    target_year: Optional[int] = None,
    max_items: int = 500,
    all_touched: bool = True,
    compress: str = "deflate",
    acquire_root: Optional[Union[str, Path]] = None,
    aoi_name: Optional[str] = None,
    filename: str = "naip_clip.tif",
    # Enhancement options
    enhance: bool = False,
    enhance_method: str = "percentile",
    p_low: float = 2.0,
    p_high: float = 98.0,
    gamma: float = 1.0,
    clahe: bool = False,
    # CSV options
    lon_col: Optional[str] = None,
    lat_col: Optional[str] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    csv_crs: str = "EPSG:4326",
    csv_mode: str = "points_bbox",
    quiet_warnings: bool = True,
) -> Path:
    configure_warnings(quiet=quiet_warnings)

    root = resolve_acquire_root(acquire_root)

    log_stage("READ AOI")
    aoi_gs = read_aoi_any(
        aoi_path=aoi_path,
        bbox=bbox,
        lon_col=lon_col,
        lat_col=lat_col,
        x_col=x_col,
        y_col=y_col,
        csv_crs=csv_crs,
        csv_mode=csv_mode,
    )
    geom = aoi_gs.iloc[0]

    nm = aoi_name if aoi_name else (Path(aoi_path).stem if aoi_path else "bbox")
    nm = _safe_name(nm)
    sig = _aoi_signature(geom)

    years_dir = f"{year_min}-{year_max}"
    mode_dir = prefer
    if prefer == "gsd" and target_gsd is not None:
        mode_dir = f"gsd_{target_gsd:g}m"
    if target_year is not None:
        years_dir = f"{target_year}"

    out_dir = root / "naip" / f"{nm}_{sig}" / years_dir / mode_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    out_clip = out_dir / filename
    manifest_path = out_dir / "manifest.json"

    # -------------------------
    # STAC search
    # -------------------------
    log_stage("ACQUIRING (STAC SEARCH + SELECTION)")
    stac = Client.open(NAIP_STAC_URL)
    dt = f"{year_min}-01-01/{year_max}-12-31"

    search = stac.search(
        collections=[NAIP_COLLECTION],
        intersects=mapping(geom),
        datetime=dt,
        max_items=max_items,
    )

    items = list(search.items())
    if not items:
        raise RuntimeError("No NAIP items found for this AOI/time range.")

    signed = [planetary_computer.sign(it) for it in items]
    infos = _collect_item_infos(signed)
    if not infos:
        raise RuntimeError("NAIP items found but none had an 'image' asset.")

    gsds = sorted({x.gsd_m for x in infos if x.gsd_m is not None})
    yrs = sorted({x.year for x in infos if x.year is not None})
    log_info(f"Found tiles: {len(infos)} | years: {yrs} | gsds(m): {gsds}")

    chosen = _pick_items(infos, prefer=prefer, target_gsd=target_gsd, target_year=target_year)
    if not chosen:
        raise RuntimeError("No NAIP items matched your selection (year/gsd filters).")

    chosen_years = sorted({c.year for c in chosen if c.year is not None})
    chosen_gsds = sorted({c.gsd_m for c in chosen if c.gsd_m is not None})
    log_info(f"Selected tiles: {len(chosen)} | years={chosen_years} | gsd(s)={chosen_gsds}")

    hrefs = [c.href for c in chosen]

    # -------------------------
    # Mosaic (memory) then clip+write
    # -------------------------
    mosaic, mprof = _merge_tiles_to_memory(hrefs)
    _clip_mosaic_array_to_aoi_and_write(
        mosaic,
        mprof,
        out_clip,
        aoi_gs,
        compress=compress,
        all_touched=all_touched,
    )

    # -------------------------
    # Enhancement (optional)
    # -------------------------
    out_final = out_clip
    if enhance:
        if enhance_raster is None:
            raise RuntimeError(
                "Enhancement requested but deadwoodai.pre.enhance_ortho is not importable."
            )
        log_stage("ENHANCING (OPTIONAL)")
        out_enh = out_dir / (Path(filename).stem + "_enh.tif")
        enhance_raster(
            in_tif=out_clip,
            out_tif=out_enh,
            method=enhance_method,
            p_low=p_low,
            p_high=p_high,
            gamma=gamma,
            clahe=clahe,
            compress=compress,
        )
        out_final = out_enh

    # -------------------------
    # Manifest + memory for SAM
    # -------------------------
    manifest = {
        "aoi_path": str(aoi_path) if aoi_path else None,
        "bbox": bbox,
        "year_min": year_min,
        "year_max": year_max,
        "prefer": prefer,
        "target_gsd": target_gsd,
        "target_year": target_year,
        "selected_years": chosen_years,
        "selected_gsds_m": chosen_gsds,
        "n_items_found": len(infos),
        "n_items_selected": len(chosen),
        "items_selected": [
            {"id": c.item_id, "year": c.year, "gsd_m": c.gsd_m, "href": c.href} for c in chosen
        ],
        "output": str(out_final),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_manifest(manifest_path, manifest)

    # Remember last imagery output for SAM
    set_last_imagery_path(str(out_final))
    log_info(f"[STATE] Saved last_imagery_path: {out_final}")

    log_stage("DONE")
    log_info(f"Output: {out_final}")
    log_info(f"Manifest: {manifest_path}")
    return out_final


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Download NAIP via Planetary Computer with stage progress, clean output, robust mosaic+clip, optional enhancement."
    )

    ap.add_argument("--aoi_path", default=None, help="AOI: .shp/.kml/.kmz/.csv or other vector")
    ap.add_argument("--bbox", default=None, help="BBox EPSG:4326 as 'minx,miny,maxx,maxy'")

    ap.add_argument("--acquire_root", default=None, help="Where to create acquire folder. Default: <repo>\\acquire")
    ap.add_argument("--aoi_name", default=None, help="Optional AOI name for folder naming")
    ap.add_argument("--filename", default="naip_clip.tif", help="Output filename inside the acquire folder")

    ap.add_argument("--lon_col", default=None)
    ap.add_argument("--lat_col", default=None)
    ap.add_argument("--x_col", default=None)
    ap.add_argument("--y_col", default=None)
    ap.add_argument("--csv_crs", default="EPSG:4326")
    ap.add_argument("--csv_mode", choices=["points_bbox", "points_hull", "polygon"], default="points_bbox")

    ap.add_argument("--year_min", type=int, default=2018)
    ap.add_argument("--year_max", type=int, default=2025)

    ap.add_argument("--prefer", choices=["best", "all", "gsd"], default="best")
    ap.add_argument("--target_gsd", type=float, default=None)
    ap.add_argument("--target_year", type=int, default=None)

    ap.add_argument("--max_items", type=int, default=500)

    # all_touched defaults to TRUE (matches your function default)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--all_touched", dest="all_touched", action="store_true", help="Use all_touched=True (default)")
    g.add_argument("--no_all_touched", dest="all_touched", action="store_false", help="Use all_touched=False")
    ap.set_defaults(all_touched=True)

    ap.add_argument("--compress", default="deflate")

    ap.add_argument("--list_only", action="store_true", help="List availability only; no download")

    # quiet warnings defaults to TRUE
    ap.add_argument("--no_quiet_warnings", action="store_true", help="Show warnings (default is quiet)")

    # Enhancement flags
    ap.add_argument("--enhance", action="store_true", help="Apply enhancement to output (percentile/gamma/CLAHE)")
    ap.add_argument("--enhance_method", default="percentile", choices=["percentile"], help="Enhancement method")
    ap.add_argument("--p_low", type=float, default=2.0)
    ap.add_argument("--p_high", type=float, default=98.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--clahe", action="store_true")

    args = ap.parse_args()

    quiet = not args.no_quiet_warnings
    configure_warnings(quiet=quiet)

    # Read AOI once
    aoi_gs = read_aoi_any(
        aoi_path=args.aoi_path,
        bbox=args.bbox,
        lon_col=args.lon_col,
        lat_col=args.lat_col,
        x_col=args.x_col,
        y_col=args.y_col,
        csv_crs=args.csv_crs,
        csv_mode=args.csv_mode,
    )

    if args.list_only:
        counts = list_naip_availability(aoi_gs, args.year_min, args.year_max, max_items=args.max_items)
        if not counts:
            print("No NAIP items found.")
            return
        print("Availability (year, gsd_m) -> count")
        for (y, gsd), c in sorted(counts.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1] or 999.0)):
            print(f"  ({y}, {gsd}) -> {c}")
        return

    download_naip_to_acquire(
        aoi_path=args.aoi_path,
        bbox=args.bbox,
        year_min=args.year_min,
        year_max=args.year_max,
        prefer=args.prefer,
        target_gsd=args.target_gsd,
        target_year=args.target_year,
        max_items=args.max_items,
        all_touched=args.all_touched,
        compress=args.compress,
        acquire_root=args.acquire_root,
        aoi_name=args.aoi_name,
        filename=args.filename,
        lon_col=args.lon_col,
        lat_col=args.lat_col,
        x_col=args.x_col,
        y_col=args.y_col,
        csv_crs=args.csv_crs,
        csv_mode=args.csv_mode,
        quiet_warnings=quiet,
        enhance=args.enhance,
        enhance_method=args.enhance_method,
        p_low=args.p_low,
        p_high=args.p_high,
        gamma=args.gamma,
        clahe=args.clahe,
    )


if __name__ == "__main__":
    main()