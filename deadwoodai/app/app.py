# deadwoodai/app/app.py
from __future__ import annotations

import os
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry import box
from shapely.ops import transform as shp_transform
import streamlit as st
import pydeck as pdk
import pyproj

# -----------------------------
# Streamlit config
# -----------------------------
st.set_page_config(
    page_title="DeadwoodAI — Post-processing Visual App",
    layout="wide",
)

# -----------------------------
# Helpers
# -----------------------------
def ensure_wgs84(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return a copy reprojected to EPSG:4326 for map display."""
    if gdf.crs is None:
        return gdf
    try:
        if str(gdf.crs).lower().endswith("4326"):
            return gdf
        return gdf.to_crs(4326)
    except Exception:
        return gdf


def compute_shape_metrics(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Compute metrics (in projected CRS for meters) if possible.
    If CRS is geographic (degrees), we reproject to a local UTM zone based on centroid.
    """
    gdf = gdf.copy()

    # Make valid (helps perimeter/area)
    try:
        gdf["geometry"] = gdf.geometry.make_valid()
    except Exception:
        gdf["geometry"] = gdf.geometry.buffer(0)

    # Detect geographic CRS
    if gdf.crs is None:
        crs_is_geographic = True
    else:
        crs_is_geographic = getattr(gdf.crs, "is_geographic", False)

    g_proj = gdf
    if crs_is_geographic:
        # choose UTM from centroid in EPSG:4326
        try:
            g_ll = gdf.to_crs(4326)
            c = g_ll.unary_union.centroid
            lon, lat = float(c.x), float(c.y)
            zone = int((lon + 180) // 6) + 1
            epsg = 32600 + zone if lat >= 0 else 32700 + zone
            g_proj = gdf.to_crs(epsg)
        except Exception:
            g_proj = gdf  # fallback

    area = g_proj.geometry.area.astype("float64")
    perim = g_proj.geometry.length.astype("float64")

    def _mbg_len_wid(geom):
        if geom is None or geom.is_empty:
            return np.nan, np.nan
        try:
            mrr = geom.minimum_rotated_rectangle
            coords = np.asarray(mrr.exterior.coords)
            edges = np.sqrt(((coords[1:5] - coords[0:4]) ** 2).sum(axis=1))
            e = np.sort(edges[:4])
            wid = float(np.mean(e[:2]))
            leng = float(np.mean(e[2:]))
            return leng, wid
        except Exception:
            minx, miny, maxx, maxy = geom.bounds
            return float(maxx - minx), float(maxy - miny)

    mbg = g_proj.geometry.apply(_mbg_len_wid)
    mbg_len = mbg.apply(lambda t: t[0])
    mbg_wid = mbg.apply(lambda t: t[1])

    elong = mbg_len / (mbg_wid.replace(0, np.nan))
    lw_ratio = elong.copy()

    compact = (4.0 * np.pi * area) / (perim.replace(0, np.nan) ** 2)

    gdf["area_m2"] = area
    gdf["perim_m"] = perim
    gdf["mbg_len_m"] = mbg_len
    gdf["mbg_wid_m"] = mbg_wid
    gdf["elong"] = elong
    gdf["lw_ratio"] = lw_ratio
    gdf["compact"] = compact

    return gdf


def bbox_filter(gdf: gpd.GeoDataFrame, bbox_geom) -> gpd.GeoDataFrame:
    """
    Fast bbox filter using spatial index.
    bbox_geom must be in the same CRS as gdf.
    """
    gdf = gdf.copy()
    if len(gdf) == 0:
        return gdf
    try:
        sidx = gdf.sindex
        hits = list(sidx.intersection(bbox_geom.bounds))
        if not hits:
            return gdf.iloc[0:0].copy()
        out = gdf.iloc[hits].copy()
        out = out[out.intersects(bbox_geom)]
        return out
    except Exception:
        minx, miny, maxx, maxy = bbox_geom.bounds
        return gdf.cx[minx:maxx, miny:maxy].copy()


def to_geojson_records(gdf_wgs84: gpd.GeoDataFrame, id_col: str, metric_cols: List[str]):
    gdf_wgs84 = gdf_wgs84.copy()
    try:
        gdf_wgs84["geometry"] = gdf_wgs84.geometry.simplify(0.00001, preserve_topology=True)
    except Exception:
        pass

    if id_col not in gdf_wgs84.columns:
        gdf_wgs84[id_col] = np.arange(len(gdf_wgs84), dtype=int)

    keep_cols = [id_col] + [c for c in metric_cols if c in gdf_wgs84.columns]
    gj = gdf_wgs84[keep_cols + ["geometry"]].to_json()
    return gj


def write_outputs(
    gdf_candidates: gpd.GeoDataFrame,
    out_dir: Path,
    base_name: str,
    driver: str = "GPKG",
):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{base_name}_candidates.{ 'gpkg' if driver.upper() == 'GPKG' else 'shp' }"
    if driver.upper() == "GPKG":
        gdf_candidates.to_file(out_path, layer="candidates", driver="GPKG")
    else:
        gdf_candidates.to_file(out_path, driver="ESRI Shapefile")
    return out_path


def filter_candidates(
    gdf: gpd.GeoDataFrame,
    min_len: float,
    max_wid: float,
    min_lw: float,
    max_compact: float,
    min_area: float,
    max_area: float,
) -> gpd.GeoDataFrame:
    need = ["area_m2", "mbg_len_m", "mbg_wid_m", "lw_ratio", "compact"]
    missing = [c for c in need if c not in gdf.columns]
    if missing:
        gdf = compute_shape_metrics(gdf)

    cand = gdf[
        (gdf["mbg_len_m"] >= min_len) &
        (gdf["mbg_wid_m"] <= max_wid) &
        (gdf["lw_ratio"] >= min_lw) &
        (gdf["compact"] <= max_compact) &
        (gdf["area_m2"] >= min_area) &
        (gdf["area_m2"] <= max_area)
    ].copy()
    return cand


def build_map(raw_wgs: gpd.GeoDataFrame, cand_wgs: gpd.GeoDataFrame) -> pdk.Deck:
    if len(cand_wgs) > 0:
        center = cand_wgs.unary_union.centroid
    elif len(raw_wgs) > 0:
        center = raw_wgs.unary_union.centroid
    else:
        center = shapely.Point(-82.0, 31.0)

    view_state = pdk.ViewState(
        latitude=float(center.y),
        longitude=float(center.x),
        zoom=18,
        pitch=0,
    )

    metric_cols = ["area_m2", "perim_m", "mbg_len_m", "mbg_wid_m", "lw_ratio", "compact", "elong"]

    raw_geojson = to_geojson_records(raw_wgs, id_col="__id", metric_cols=metric_cols)
    cand_geojson = to_geojson_records(cand_wgs, id_col="__id", metric_cols=metric_cols)

    raw_layer = pdk.Layer(
        "GeoJsonLayer",
        data=raw_geojson,
        pickable=True,
        stroked=True,
        filled=False,
        get_line_color=[120, 120, 120],
        get_line_width=1,
        line_width_min_pixels=1,
    )

    cand_layer = pdk.Layer(
        "GeoJsonLayer",
        data=cand_geojson,
        pickable=True,
        stroked=True,
        filled=True,
        get_fill_color=[255, 140, 0, 110],
        get_line_color=[255, 90, 0],
        get_line_width=2,
        line_width_min_pixels=2,
    )

    tooltip = {
        "html": """
        <div style="font-family: monospace;">
        <b>ID</b>: {__id}<br/>
        <b>len</b>: {mbg_len_m} m<br/>
        <b>wid</b>: {mbg_wid_m} m<br/>
        <b>lw</b>: {lw_ratio}<br/>
        <b>area</b>: {area_m2} m²<br/>
        <b>compact</b>: {compact}<br/>
        </div>
        """,
        "style": {"backgroundColor": "white", "color": "black"},
    }

    deck = pdk.Deck(
        layers=[raw_layer, cand_layer],
        initial_view_state=view_state,
        map_style="road",
        tooltip=tooltip,
    )
    return deck


@st.cache_data(show_spinner=False)
def load_layer(path: str, layer: str) -> gpd.GeoDataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"Not found: {path}")

    if layer.strip():
        gdf = gpd.read_file(path, layer=layer.strip())
    else:
        layers = gpd.list_layers(path)
        gdf = gpd.read_file(path, layer=layers.iloc[0]["name"])
    return gdf


def get_bounds_wgs84(gdf: gpd.GeoDataFrame):
    """Return dataset bounds in EPSG:4326 (minlon,minlat,maxlon,maxlat) + center."""
    if len(gdf) == 0:
        return (-82.0, 31.0, -82.0, 31.0), (-82.0, 31.0)
    g_ll = ensure_wgs84(gdf)
    minx, miny, maxx, maxy = g_ll.total_bounds
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    return (float(minx), float(miny), float(maxx), float(maxy)), (float(cx), float(cy))


def view_to_dataset_bbox(gdf: gpd.GeoDataFrame, bounds_wgs84: dict) -> shapely.Geometry:
    """
    Convert map bounds (lon/lat) into dataset CRS bbox polygon for filtering.
    bounds_wgs84: {'west','south','east','north'}
    """
    west = float(bounds_wgs84["west"])
    south = float(bounds_wgs84["south"])
    east = float(bounds_wgs84["east"])
    north = float(bounds_wgs84["north"])
    bbox_ll = box(west, south, east, north)

    if gdf.crs is None:
        return bbox_ll

    try:
        if str(gdf.crs).lower().endswith("4326") or str(gdf.crs).lower() == "epsg:4326":
            return bbox_ll
        transformer = pyproj.Transformer.from_crs("EPSG:4326", gdf.crs, always_xy=True)
        return shp_transform(transformer.transform, bbox_ll)
    except Exception:
        return bbox_ll


def make_picker_deck(center_lonlat, zoom=16):
    """PyDeck view-only map so user can zoom/pan; we read view_state from it."""
    view_state = pdk.ViewState(
        longitude=float(center_lonlat[0]),
        latitude=float(center_lonlat[1]),
        zoom=float(zoom),
        pitch=0,
    )

    # A tiny invisible layer (deck needs at least one layer in some cases)
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=[{"lon": float(center_lonlat[0]), "lat": float(center_lonlat[1])}],
        get_position=["lon", "lat"],
        get_radius=1,
        pickable=False,
        opacity=0.0,
    )

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        map_style="road",
        tooltip=None,
    )
    return deck


# -----------------------------
# UI
# -----------------------------
st.title("DeadwoodAI — Post-processing Visual App")

with st.sidebar:
    st.header("1) Load data")
    gpkg_path = st.text_input(
        "Input GPKG path",
        value=r"E:\DAP\Hitchiti_a\Hitchiti-Road-2-24-2022-orthophoto_sam_segments.gpkg",
    )
    layer_name = st.text_input("Layer name (blank = first layer)", value="")

    st.header("2) Thresholds (candidate logs)")
    min_len = st.slider("min_mbg_len_m", 0.0, 50.0, 1.5, 0.1)
    max_wid = st.slider("max_mbg_wid_m", 0.0, 10.0, 1.5, 0.1)
    min_lw  = st.slider("min_lw_ratio", 1.0, 50.0, 6.0, 0.5)
    max_compact = st.slider("max_compact", 0.0, 1.0, 0.35, 0.01)
    min_area = st.slider("min_area_m2", 0.0, 50.0, 0.10, 0.05)
    max_area = st.slider("max_area_m2", 0.0, 200.0, 20.0, 0.5)

    st.header("3) Export")
    out_dir = st.text_input("Output directory", value=r"E:\DAP\Hitchiti_a\deadwoodai_out")
    out_fmt = st.selectbox("Format", ["GPKG", "SHP"])
    base_name = st.text_input("Basename", value="Hitchiti_Road_test")

    st.header("4) Actions")
    load_btn = st.button("Load dataset (no bbox typing)", type="primary")
    update_btn = st.button("Use current map view as preview window")
    export_btn = st.button("Export candidates (from current preview window)")

# -----------------------------
# Session state
# -----------------------------
if "gdf_all" not in st.session_state:
    st.session_state.gdf_all = None
if "bbox_bounds_wgs84" not in st.session_state:
    st.session_state.bbox_bounds_wgs84 = None
if "gdf_win" not in st.session_state:
    st.session_state.gdf_win = None
if "cand" not in st.session_state:
    st.session_state.cand = None

# -----------------------------
# Load dataset
# -----------------------------
if load_btn:
    try:
        gdf_all = load_layer(gpkg_path, layer_name)
        st.session_state.gdf_all = gdf_all
        bounds_ll, center_ll = get_bounds_wgs84(gdf_all)
        st.session_state.center_ll = center_ll
        st.session_state.bounds_ll = bounds_ll
        st.session_state.bbox_bounds_wgs84 = None
        st.session_state.gdf_win = None
        st.session_state.cand = None
        st.success(f"Loaded {len(gdf_all)} features. CRS: {gdf_all.crs}")
    except Exception as e:
        st.error(str(e))
        st.stop()

# If dataset not loaded yet, stop with instructions
if st.session_state.gdf_all is None:
    st.info("Click **Load dataset (no bbox typing)** in the sidebar to start.")
    st.stop()

gdf_all = st.session_state.gdf_all
center_ll = st.session_state.get("center_ll", (-82.0, 31.0))

# -----------------------------
# Map view picker (zoom/pan)
# -----------------------------
st.subheader("1) Zoom/pan the map, then click: “Use current map view as preview window”")
st.caption("No bbox typing. The app uses your current map extent as the preview window for fast filtering + metrics.")

picker = make_picker_deck(center_ll, zoom=16)
picker_event = st.pydeck_chart(picker, use_container_width=True)

# Streamlit/PyDeck returns view state differently across versions; handle best-effort
current_view = None
try:
    # Newer streamlit returns dict with 'view_state'
    if isinstance(picker_event, dict) and "view_state" in picker_event:
        current_view = picker_event["view_state"]
except Exception:
    current_view = None

# -----------------------------
# Update preview window from current view
# -----------------------------
if update_btn:
    # Fallback: if pydeck doesn't return view bounds, we approximate a bbox around center using zoom
    # (Still avoids typing, and works consistently.)
    try:
        # Try to extract center/zoom from view_state
        if current_view:
            lon = float(current_view.get("longitude", center_ll[0]))
            lat = float(current_view.get("latitude", center_ll[1]))
            zoom = float(current_view.get("zoom", 16.0))
        else:
            lon, lat, zoom = float(center_ll[0]), float(center_ll[1]), 16.0

        # Approximate degrees span from zoom (rough; good enough for preview window)
        # At zoom 16, ~0.01° is ~1 km; we scale down as zoom increases.
        span = 0.02 / (2 ** (zoom - 14))  # heuristic
        west, east = lon - span, lon + span
        south, north = lat - span, lat + span

        st.session_state.bbox_bounds_wgs84 = {"west": west, "south": south, "east": east, "north": north}

        bbox_geom = view_to_dataset_bbox(gdf_all, st.session_state.bbox_bounds_wgs84)

        with st.spinner("Filtering to current map view (fast spatial index)…"):
            gdf_win = bbox_filter(gdf_all, bbox_geom)

        st.session_state.gdf_win = gdf_win

        with st.spinner("Computing shape metrics on preview subset…"):
            needed = {"area_m2", "mbg_len_m", "mbg_wid_m", "lw_ratio", "compact"}
            if not needed.issubset(set(gdf_win.columns)):
                gdf_win = compute_shape_metrics(gdf_win)
            st.session_state.gdf_win = gdf_win

        cand = filter_candidates(
            gdf_win,
            min_len=min_len,
            max_wid=max_wid,
            min_lw=min_lw,
            max_compact=max_compact,
            min_area=min_area,
            max_area=max_area,
        )
        st.session_state.cand = cand
        st.success(f"Preview window features: {len(gdf_win)} | Candidates: {len(cand)}")
    except Exception as e:
        st.error(f"Failed to build preview window from map view: {e}")

# If we have a preview window, render polygons
gdf_win = st.session_state.gdf_win
cand = st.session_state.cand

if gdf_win is None:
    st.info("Zoom/pan, then click **Use current map view as preview window**.")
    st.stop()

st.subheader("2) Polygon map preview (raw + candidates)")
raw_wgs = ensure_wgs84(gdf_win)
cand_wgs = ensure_wgs84(cand) if cand is not None else raw_wgs.iloc[0:0].copy()

# Reduce draw load
draw_limit = 6000
if len(raw_wgs) > draw_limit:
    raw_wgs = raw_wgs.sample(draw_limit, random_state=7)
if len(cand_wgs) > draw_limit:
    cand_wgs = cand_wgs.sample(draw_limit, random_state=7)

deck = build_map(raw_wgs, cand_wgs)
st.pydeck_chart(deck, use_container_width=True)

st.caption(
    "Tip: zoom into a log cluster, click **Use current map view as preview window**, then adjust thresholds."
)

# Stats
st.subheader("3) Preview stats (candidates)")
cols_show = ["area_m2", "mbg_len_m", "mbg_wid_m", "lw_ratio", "compact"]
if cand is not None and len(cand) > 0:
    st.dataframe(cand[cols_show].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).T)
else:
    st.info("No candidates with current thresholds in this preview window.")

# Export
if export_btn:
    if cand is None or len(cand) == 0:
        st.error("No candidates to export for the current preview window.")
        st.stop()

    out_path = write_outputs(
        cand,
        out_dir=Path(out_dir),
        base_name=base_name,
        driver=out_fmt,
    )
    st.success(f"Exported: {out_path}")
