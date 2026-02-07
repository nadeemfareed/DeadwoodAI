# straighten_logs_centerline.py
# ------------------------------------------------------------
# Replace SAM pixel-zigzag log edges by:
#   - centerline extracted from cross-section centroids
#   - RDP polyline simplification (shortest-length straight segments)
#   - optional Chaikin smoothing
#   - tapered reconstruction via variable-radius buffering
#
# Output: <input>_centerline_tapered.shp  (unless user supplies output)
#
# Requirements:
#   conda/pip install geopandas shapely numpy pyproj rtree
# Notes:
#   This version fixes the Shapely error:
#     NotImplementedError: Component rings have coordinate sequences, but the polygon does not
#   by intersecting CROSS-SECTIONS with poly.boundary and extracting coords safely.
# ------------------------------------------------------------

import os
import sys
import math
import numpy as np
import geopandas as gpd

from shapely.geometry import (
    LineString,
    Polygon,
    MultiPolygon,
    Point,
    MultiPoint,
    MultiLineString,
    GeometryCollection,
)
from shapely.ops import unary_union
from shapely.validation import make_valid

PI = math.pi

# ----------------------------
# LOG GATE (use your attributes)
# ----------------------------
ELONG_MIN = 8.0
COMPACT_MAX = 0.25
USE_COMPACT_GATE = True
MIN_AREA_M2 = 0.2

# ----------------------------
# CENTERLINE SAMPLING
# ----------------------------
N_STATIONS = 45           # more = better centerline, slower
XSEC_LEN_FACTOR = 0.35    # cross-section half-length factor relative to log length
XSEC_THICKNESS = 0.05     # meters; thin slice for intersection (used only for centroid robustness)

# ----------------------------
# WIDTH / TAPER
# ----------------------------
SMOOTH_WIDTH_WIN = 7      # odd: 5,7,9...
ENFORCE_MONOTONIC_TAPER = True
R_MIN = 0.02              # meters
R_MAX = 2.50              # meters

# ----------------------------
# "SHORT STRAIGHT LINES" + SMOOTHING
# ----------------------------
RDP_TOL = 0.12            # meters; higher => fewer straight segments (try 0.05–0.30)
USE_CHAIKIN = True
CHAIKIN_ITERS = 2         # 0..4; more = smoother

# ----------------------------
# RECONSTRUCTION RESOLUTION
# ----------------------------
BUFFER_SEGMENTS = 120     # number of buffered pieces along the (smoothed) centerline
CAP_STYLE = 1             # 1=round, 2=flat, 3=square
JOIN_STYLE = 1            # 1=round, 2=mitre, 3=bevel


def is_geographic(crs) -> bool:
    try:
        return bool(crs and crs.is_geographic)
    except Exception:
        return False


def utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 + zone) if lat >= 0 else (32700 + zone)


def ensure_valid(geom):
    if geom is None:
        return geom
    try:
        if geom.is_empty:
            return geom
    except Exception:
        return geom

    try:
        if geom.is_valid:
            return geom
        return make_valid(geom)
    except Exception:
        try:
            return geom.buffer(0)
        except Exception:
            return geom


def compute_metrics(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf["geometry"] = gdf["geometry"].apply(ensure_valid)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()

    gdf["area_m2"] = gdf.geometry.area.astype(float)
    gdf["perim_m"] = gdf.geometry.length.astype(float)

    eps = 1e-12
    a = gdf["area_m2"].values
    p = gdf["perim_m"].values
    gdf["elong"] = (p * p) / (4.0 * PI * (a + eps))
    gdf["compact"] = (4.0 * PI * (a + eps)) / (p * p + eps)
    return gdf


def polygon_boundary_points(poly: Polygon) -> np.ndarray:
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)
    if len(coords) > 2 and np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    return coords


def pca_axis(points_xy: np.ndarray):
    if points_xy.shape[0] < 3:
        return None
    center = points_xy.mean(axis=0)
    X = points_xy - center
    C = np.cov(X.T)
    vals, vecs = np.linalg.eigh(C)
    axis = vecs[:, np.argmax(vals)]
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    t = X @ axis
    tmin, tmax = float(t.min()), float(t.max())
    return center, axis, tmin, tmax


def moving_average(x: np.ndarray, win: int) -> np.ndarray:
    win = int(win)
    if win < 3 or win % 2 == 0:
        return x
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    k = np.ones(win, dtype=np.float64) / win
    return np.convolve(xp, k, mode="valid")


def rdp_simplify(points: np.ndarray, eps: float) -> np.ndarray:
    """
    Ramer–Douglas–Peucker polyline simplification.
    points: Nx2
    eps: distance tolerance (meters)
    """
    if len(points) < 3:
        return points

    def perpendicular_dist(p, a, b):
        ab = b - a
        denom = np.linalg.norm(ab) + 1e-12
        t = np.dot(p - a, ab) / (denom * denom)
        t = max(0.0, min(1.0, t))
        proj = a + t * ab
        return np.linalg.norm(p - proj)

    a = points[0]
    b = points[-1]

    dmax = -1.0
    idx = -1
    for i in range(1, len(points) - 1):
        d = perpendicular_dist(points[i], a, b)
        if d > dmax:
            dmax = d
            idx = i

    if dmax > eps:
        left = rdp_simplify(points[: idx + 1], eps)
        right = rdp_simplify(points[idx:], eps)
        return np.vstack([left[:-1], right])
    else:
        return np.vstack([a, b])


def chaikin_smooth(points: np.ndarray, iters: int = 1) -> np.ndarray:
    """
    Chaikin corner-cutting for open polylines.
    """
    pts = points.copy()
    for _ in range(max(0, int(iters))):
        if len(pts) < 3:
            break
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p = pts[i]
            q = pts[i + 1]
            Q = 0.75 * p + 0.25 * q
            R = 0.25 * p + 0.75 * q
            new_pts.append(Q)
            new_pts.append(R)
        new_pts.append(pts[-1])
        pts = np.asarray(new_pts, dtype=np.float64)
    return pts


# -------------------------------------------------------------------
# FIXED GEOMETRY HELPERS (avoid .coords on Polygons)
# -------------------------------------------------------------------
def _extract_line_coords(geom):
    """
    Return list of (x,y) coords from line-like parts of a shapely geometry.
    Safely ignores Polygons (which do not expose .coords).
    """
    if geom is None or geom.is_empty:
        return []

    gt = geom.geom_type

    if gt in ("LineString", "LinearRing"):
        return list(geom.coords)

    if gt == "MultiLineString":
        pts = []
        for g in geom.geoms:
            if not g.is_empty:
                pts.extend(list(g.coords))
        return pts

    if gt == "GeometryCollection":
        pts = []
        for g in geom.geoms:
            pts.extend(_extract_line_coords(g))
        return pts

    return []


def measure_width_and_center(poly: Polygon, center: np.ndarray, axis: np.ndarray, t: float, xsec_half_len: float):
    """
    Robust cross-section width measurement + center:
      - Build a cross-section line perpendicular to the PCA axis.
      - Center comes from a thin-slice intersection centroid (more stable).
      - Width comes from intersecting the *polygon boundary* with the cross-section line
        (avoids Polygon intersection results -> no .coords crashes).
    """
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    p = center + float(t) * axis
    perp = np.array([-axis[1], axis[0]], dtype=np.float64)
    perp = perp / (np.linalg.norm(perp) + 1e-12)

    a = p - xsec_half_len * perp
    b = p + xsec_half_len * perp
    xsec_line = LineString([tuple(a), tuple(b)])

    # 1) center from intersection centroid (thick slice)
    slice_poly = xsec_line.buffer(XSEC_THICKNESS, cap_style=2, join_style=2)
    inter_slice = poly.intersection(slice_poly)
    if inter_slice.is_empty:
        return None, None

    try:
        c = inter_slice.centroid
        cxy = np.array([c.x, c.y], dtype=np.float64)
    except Exception:
        return None, None

    # 2) width from boundary intersection with the cross-section line (SAFE)
    inter = poly.boundary.intersection(xsec_line)

    coords = _extract_line_coords(inter)

    # If the boundary intersection is only points (tangent or tiny), fall back to points list
    if not coords and inter is not None and (not inter.is_empty):
        if inter.geom_type == "Point":
            coords = [(inter.x, inter.y)]
        elif inter.geom_type == "MultiPoint":
            coords = [(pt.x, pt.y) for pt in inter.geoms]
        elif inter.geom_type == "GeometryCollection":
            # collect points too
            tmp = []
            for g in inter.geoms:
                if g.geom_type == "Point":
                    tmp.append((g.x, g.y))
                elif g.geom_type == "MultiPoint":
                    tmp.extend([(p.x, p.y) for p in g.geoms])
            coords = tmp

    if len(coords) < 2:
        return cxy, None

    pts = np.asarray(coords, dtype=np.float64)
    proj = (pts - cxy) @ perp
    w = float(proj.max() - proj.min())
    if not np.isfinite(w) or w <= 0:
        w = None
    return cxy, w


def build_centerline_and_radii(poly: Polygon):
    """
    Returns:
      - centerline points (Nx2) ordered butt->tip
      - radii at stations (N,)
    """
    pts = polygon_boundary_points(poly)
    fit = pca_axis(pts)
    if fit is None:
        return None, None
    center, axis, tmin, tmax = fit
    L = tmax - tmin
    if L <= 0.8:
        return None, None

    xsec_half_len = max(1.0, XSEC_LEN_FACTOR * L)
    ts = np.linspace(tmin, tmax, N_STATIONS)

    centers = []
    widths = []
    for tt in ts:
        cxy, w = measure_width_and_center(poly, center, axis, float(tt), xsec_half_len)
        if cxy is None:
            continue
        centers.append(cxy)
        widths.append(w if w is not None else np.nan)

    if len(centers) < max(10, N_STATIONS // 3):
        return None, None

    centers = np.asarray(centers, dtype=np.float64)
    widths = np.asarray(widths, dtype=np.float64)

    # fill missing widths by interpolation
    if np.isnan(widths).any():
        ok = ~np.isnan(widths)
        if ok.sum() >= 5:
            widths = np.interp(np.arange(len(widths)), np.where(ok)[0], widths[ok])
        else:
            return None, None

    # smooth widths -> radii
    widths_s = moving_average(widths, SMOOTH_WIDTH_WIN)
    radii = np.clip(widths_s / 2.0, R_MIN, R_MAX)

    # ensure butt->tip direction: butt should be thicker on average
    if radii[0] < radii[-1]:
        centers = centers[::-1]
        radii = radii[::-1]

    if ENFORCE_MONOTONIC_TAPER:
        r2 = radii.copy()
        for i in range(1, len(r2)):
            if r2[i] > r2[i - 1]:
                r2[i] = r2[i - 1]
        radii = r2

    return centers, radii


def rebuild_tapered_polygon_from_centerline(cl_pts: np.ndarray, radii: np.ndarray):
    """
    Build tapered polygon by buffering short segments along (smoothed) centerline,
    with radius interpolated.
    """
    if cl_pts is None or len(cl_pts) < 2:
        return None

    dif = np.diff(cl_pts, axis=0)
    seglen = np.sqrt((dif ** 2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(seglen)])
    total = float(s[-1])
    if total <= 0:
        return None

    # radii defined along stations; map to arc-length
    s_station = np.linspace(0.0, total, len(radii))

    # target samples
    s_new = np.linspace(0.0, total, BUFFER_SEGMENTS + 1)
    x_new = np.interp(s_new, s, cl_pts[:, 0])
    y_new = np.interp(s_new, s, cl_pts[:, 1])
    r_mid = np.interp((s_new[:-1] + s_new[1:]) / 2.0, s_station, radii)

    pieces = []
    for i in range(BUFFER_SEGMENTS):
        p0 = (float(x_new[i]), float(y_new[i]))
        p1 = (float(x_new[i + 1]), float(y_new[i + 1]))
        seg = LineString([p0, p1])
        piece = seg.buffer(float(r_mid[i]), cap_style=CAP_STYLE, join_style=JOIN_STYLE)
        if not piece.is_empty:
            pieces.append(piece)

    if not pieces:
        return None

    out = unary_union(pieces)
    out = ensure_valid(out)
    if out is None or out.is_empty:
        return None

    if isinstance(out, MultiPolygon):
        out = max(list(out.geoms), key=lambda g: g.area)

    return out


def smooth_log_polygon(poly: Polygon):
    """
    Full pipeline:
      polygon -> centerline -> RDP -> Chaikin -> rebuild tapered polygon
    """
    centers, radii = build_centerline_and_radii(poly)
    if centers is None:
        return None

    # RDP on the centerline: shortest-length straight segments
    cl = rdp_simplify(centers, RDP_TOL)

    # optional smoothing
    if USE_CHAIKIN and CHAIKIN_ITERS > 0:
        cl = chaikin_smooth(cl, CHAIKIN_ITERS)

    # resample radii to match new polyline length (preserve taper)
    idx_old = np.linspace(0.0, 1.0, len(radii))
    idx_new = np.linspace(0.0, 1.0, len(cl))
    radii_new = np.interp(idx_new, idx_old, radii)

    if ENFORCE_MONOTONIC_TAPER:
        r2 = radii_new.copy()
        for i in range(1, len(r2)):
            if r2[i] > r2[i - 1]:
                r2[i] = r2[i - 1]
        radii_new = r2

    return rebuild_tapered_polygon_from_centerline(cl, radii_new)


def main():
    print("=== Centerline straightening + tapered rebuild (fix zig-zag logs) ===\n")

    # NOTE: strip quotes so you can paste "E:\path\file.shp" OR E:\path\file.shp
    in_path = input("Enter input shapefile path (.shp): ").strip().strip('"').strip("'")
    if not in_path or not os.path.exists(in_path):
        print("Input shapefile not found.")
        sys.exit(1)

    default_out = os.path.splitext(in_path)[0] + "_centerline_tapered.shp"
    out_path = input(
        f"Enter output shapefile path (Enter for default):\n[{default_out}]\n> "
    ).strip().strip('"').strip("'")
    if not out_path:
        out_path = default_out

    gdf0 = gpd.read_file(in_path)
    if gdf0.empty:
        print("No features found.")
        sys.exit(0)

    src_crs = gdf0.crs
    if src_crs is None:
        print("WARNING: CRS missing; assumes meters. If geographic, results will be wrong.")
        gdf_m = gdf0.copy()
        crs_back = None
    else:
        crs_back = src_crs
        if is_geographic(src_crs):
            c = gdf0.geometry.unary_union.centroid
            utm = utm_epsg_from_lonlat(float(c.x), float(c.y))
            gdf_m = gdf0.to_crs(epsg=utm)
            print(f"Projected to UTM EPSG:{utm} for metric processing.")
        else:
            gdf_m = gdf0.copy()

    # ensure metrics exist
    need = {"area_m2", "perim_m", "elong", "compact"}
    if not need.issubset(set(gdf_m.columns)):
        gdf_m = compute_metrics(gdf_m)
    else:
        gdf_m = gdf_m.copy()
        gdf_m["geometry"] = gdf_m["geometry"].apply(ensure_valid)
        gdf_m = gdf_m[gdf_m.geometry.notna() & ~gdf_m.geometry.is_empty].copy()
        gdf_m = gdf_m.reset_index(drop=True)

    out_geoms = []
    changed = 0
    kept = 0

    for _, row in gdf_m.iterrows():
        geom = ensure_valid(row.geometry)
        if geom is None or geom.is_empty:
            out_geoms.append(None)
            continue

        if isinstance(geom, MultiPolygon):
            poly = max(list(geom.geoms), key=lambda g: g.area)
        elif isinstance(geom, Polygon):
            poly = geom
        else:
            out_geoms.append(geom)
            kept += 1
            continue

        area_m2 = float(row.get("area_m2", poly.area))
        elong = float(row.get("elong", 0.0))
        compact = float(row.get("compact", 1.0))

        is_log = (area_m2 >= MIN_AREA_M2) and (elong >= ELONG_MIN) and (not USE_COMPACT_GATE or compact <= COMPACT_MAX)
        if not is_log:
            out_geoms.append(geom)
            kept += 1
            continue

        sm = smooth_log_polygon(poly)
        if sm is None:
            out_geoms.append(geom)
            kept += 1
        else:
            out_geoms.append(sm)
            changed += 1

    gdf_out = gdf_m.copy()
    gdf_out["geometry"] = out_geoms
    gdf_out = gdf_out[gdf_out.geometry.notna() & ~gdf_out.geometry.is_empty].copy()

    # recompute metrics after geometry changes
    gdf_out = compute_metrics(gdf_out)

    # back to original CRS
    if crs_back is not None and gdf_out.crs is not None and str(gdf_out.crs) != str(crs_back):
        gdf_out = gdf_out.to_crs(crs_back)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print("\nWriting:", out_path)
    gdf_out.to_file(out_path, driver="ESRI Shapefile")

    print("\nDone.")
    print(f"Total features  : {len(gdf0)}")
    print(f"Logs smoothed   : {changed}")
    print(f"Unchanged       : {kept}")
    print("Fields updated  : area_m2, perim_m, elong, compact")
    print("\nTip: If the centerline is still slightly wavy, increase RDP_TOL (e.g., 0.20).")
    print("Tip: If you lose curvature too much, decrease RDP_TOL (e.g., 0.07).")


if __name__ == "__main__":
    main()
