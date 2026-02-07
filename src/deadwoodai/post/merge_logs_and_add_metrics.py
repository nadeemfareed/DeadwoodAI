# merge_logs_and_add_metrics.py
# ------------------------------------------------------------
# DeadwoodSeg post-processing:
# 1) Ask user for an input .shp
# 2) Add/compute: area_m2, perim_m, elong, compact
# 3) Merge duplicate/overlapping polygons that belong to the same log:
#    - Build overlap graph using intersection coverage of the smaller polygon
#    - Merge each connected group into the largest polygon (by area)
#    - Recompute metrics after merging
#
# Requirements (in your deadwoodseg conda env):
#   pip install geopandas shapely pyproj rtree
# (rtree may not be required if GeoPandas has a working spatial index already)
# ------------------------------------------------------------

import os
import math
import sys
import warnings

import geopandas as gpd
from shapely.ops import unary_union
from shapely.geometry import Polygon, MultiPolygon
from shapely.validation import make_valid

PI = math.pi


# ----------------------------
# TUNABLE RULES (good defaults)
# ----------------------------
PRIMARY_DUP_RATIO = 0.90       # I / min(areaA, areaB)
SECONDARY_DUP_RATIO = 0.70     # optional weaker overlap rule
USE_SECONDARY_RULE = True

# log-like gate (prevents merging round crowns into logs)
LOG_ELONG_MIN = 8.0
LOG_COMPACT_MAX = 0.20

# for secondary rule: centroid distance normalized by sqrt(area_min)
SECONDARY_DN_MAX = 1.5

# Small area filter when selecting final log candidates (optional)
# (You can leave these as None to not filter anything)
FINAL_MIN_AREA_M2 = None       # e.g. 0.5


def is_geographic(crs) -> bool:
    try:
        return bool(crs and crs.is_geographic)
    except Exception:
        return False


def utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    """Pick a UTM EPSG based on lon/lat."""
    zone = int((lon + 180) // 6) + 1
    if lat >= 0:
        return 32600 + zone  # WGS84 / UTM North
    else:
        return 32700 + zone  # WGS84 / UTM South


def ensure_valid_geom(geom):
    """Fix invalid geometries safely."""
    if geom is None or geom.is_empty:
        return geom
    try:
        if geom.is_valid:
            return geom
        # Shapely 2.x: make_valid exists
        return make_valid(geom)
    except Exception:
        # Fallback: buffer(0) trick
        try:
            return geom.buffer(0)
        except Exception:
            return geom


def compute_metrics(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Compute area_m2, perim_m, elong, compact in current CRS units (assumed meters)."""
    gdf = gdf.copy()
    # geometry might be invalid from unions
    gdf["geometry"] = gdf["geometry"].apply(ensure_valid_geom)

    # area & perimeter
    gdf["area_m2"] = gdf.geometry.area.astype(float)
    gdf["perim_m"] = gdf.geometry.length.astype(float)

    # avoid divide by zero
    a = gdf["area_m2"].values
    p = gdf["perim_m"].values
    eps = 1e-12

    # elong = p^2 / (4*pi*a)
    gdf["elong"] = (p * p) / (4.0 * PI * (a + eps))

    # compact = 4*pi*a / p^2
    gdf["compact"] = (4.0 * PI * (a + eps)) / (p * p + eps)

    return gdf


def log_like(row) -> bool:
    """Log-like gate using elong / compact."""
    e = float(row.get("elong", 0.0))
    c = float(row.get("compact", 1.0))
    return (e >= LOG_ELONG_MIN) or (c <= LOG_COMPACT_MAX)


def normalized_centroid_distance(geomA, geomB, area_min: float) -> float:
    """Dn = distance(centroids)/sqrt(area_min)."""
    if area_min <= 0:
        return float("inf")
    d = geomA.centroid.distance(geomB.centroid)
    return float(d / math.sqrt(area_min))


def should_merge(A_idx, B_idx, gdf) -> bool:
    """
    Decide if two polygons are duplicate segments of the same log.
    Uses overlap ratio + log-like gate; optional centroid secondary rule.
    """
    ga = gdf.at[A_idx, "geometry"]
    gb = gdf.at[B_idx, "geometry"]
    if (ga is None) or (gb is None) or ga.is_empty or gb.is_empty:
        return False

    # Must intersect/touch (we use intersects; for "touch only" intersection area = 0)
    if not ga.intersects(gb):
        return False

    inter = ga.intersection(gb)
    if inter.is_empty:
        return False

    inter_area = float(inter.area)
    if inter_area <= 0:
        return False

    areaA = float(gdf.at[A_idx, "area_m2"])
    areaB = float(gdf.at[B_idx, "area_m2"])
    area_min = min(areaA, areaB)
    if area_min <= 0:
        return False

    dup_ratio = inter_area / area_min  # coverage of smaller polygon

    la = log_like(gdf.loc[A_idx])
    lb = log_like(gdf.loc[B_idx])

    # Primary strong rule
    if (dup_ratio >= PRIMARY_DUP_RATIO) and (la or lb):
        return True

    # Optional secondary weaker rule (needs both log-like + centroid closeness)
    if USE_SECONDARY_RULE and (dup_ratio >= SECONDARY_DUP_RATIO) and la and lb:
        dn = normalized_centroid_distance(ga, gb, area_min)
        if dn <= SECONDARY_DN_MAX:
            return True

    return False


class DSU:
    """Disjoint-set union (Union-Find) for grouping overlaps."""
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def merge_overlaps_into_largest(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Build overlap graph using spatial index and rules, then merge each connected group
    into the largest polygon (by area_m2). Keep attributes of the largest polygon,
    replace its geometry with union, drop others.
    """
    gdf = gdf.copy()
    gdf = gdf.reset_index(drop=True)

    n = len(gdf)
    if n == 0:
        return gdf

    # spatial index
    try:
        sidx = gdf.sindex
    except Exception as e:
        raise RuntimeError(
            "GeoPandas spatial index is not available. Install rtree or pygeos/shapely>=2.\n"
            "Try: pip install rtree"
        ) from e

    dsu = DSU(n)

    # Iterate candidates: for each polygon, query bbox neighbors with sindex
    for i in range(n):
        gi = gdf.at[i, "geometry"]
        if gi is None or gi.is_empty:
            continue
        bbox = gi.bounds
        # candidates by bbox overlap
        cand = list(sidx.intersection(bbox))
        for j in cand:
            if j <= i:
                continue
            # fast reject: must intersect
            gj = gdf.at[j, "geometry"]
            if gj is None or gj.is_empty:
                continue
            if not gi.intersects(gj):
                continue

            if should_merge(i, j, gdf):
                dsu.union(i, j)

    # group indices by root
    groups = {}
    for i in range(n):
        r = dsu.find(i)
        groups.setdefault(r, []).append(i)

    # If no merges, return as-is
    if all(len(v) == 1 for v in groups.values()):
        return gdf

    keep_rows = []
    drop_set = set()

    for root, idxs in groups.items():
        if len(idxs) == 1:
            keep_rows.append(idxs[0])
            continue

        # choose largest polygon by area
        idxs_sorted = sorted(idxs, key=lambda k: float(gdf.at[k, "area_m2"]), reverse=True)
        keep = idxs_sorted[0]
        others = idxs_sorted[1:]

        # union geometry of the whole group
        geoms = [gdf.at[k, "geometry"] for k in idxs_sorted if gdf.at[k, "geometry"] is not None]
        merged_geom = unary_union(geoms)
        merged_geom = ensure_valid_geom(merged_geom)

        gdf.at[keep, "geometry"] = merged_geom

        # mark drops
        for k in others:
            drop_set.add(k)

        keep_rows.append(keep)

    out = gdf.drop(index=list(drop_set)).reset_index(drop=True)

    # recompute metrics after merges
    out = compute_metrics(out)

    # optional final area filter
    if FINAL_MIN_AREA_M2 is not None:
        out = out[out["area_m2"] >= float(FINAL_MIN_AREA_M2)].reset_index(drop=True)

    return out


def main():
    print("=== DeadwoodSeg: Add metrics + merge overlapping log polygons ===\n")
    in_path = input("Enter input shapefile path (.shp): ").strip().strip('"').strip("'")
    if not in_path:
        print("No input provided. Exiting.")
        sys.exit(1)
    if not os.path.exists(in_path):
        print(f"Input not found: {in_path}")
        sys.exit(1)

    default_out = os.path.splitext(in_path)[0] + "_metrics_merged.shp"
    out_path = input(f"Enter output shapefile path (or press Enter for default):\n[{default_out}]\n> ").strip().strip('"').strip("'")
    if not out_path:
        out_path = default_out

    print("\nReading:", in_path)
    gdf0 = gpd.read_file(in_path)

    if gdf0.empty:
        print("Shapefile has no features. Exiting.")
        sys.exit(0)

    if gdf0.crs is None:
        print("WARNING: Input has no CRS. Metrics will be meaningless unless CRS units are meters.")
        metric_gdf = gdf0.copy()
        out_crs = None
    else:
        out_crs = gdf0.crs

        # If geographic, reproject to a local UTM for correct meters-based metrics,
        # then write back in original CRS for compatibility.
        if is_geographic(gdf0.crs):
            warnings.warn(
                "Input CRS is geographic (degrees). Reprojecting to local UTM for metric calculations."
            )
            # estimate UTM from centroid
            c = gdf0.geometry.unary_union.centroid
            lon, lat = float(c.x), float(c.y)
            epsg = utm_epsg_from_lonlat(lon, lat)
            metric_gdf = gdf0.to_crs(epsg=epsg)
            metric_crs = metric_gdf.crs
            print(f"Reprojected to {metric_crs.to_string()} for metric computations.")
        else:
            metric_gdf = gdf0.copy()

    # Ensure valid geometries first
    metric_gdf["geometry"] = metric_gdf["geometry"].apply(ensure_valid_geom)
    metric_gdf = metric_gdf[~metric_gdf.geometry.is_empty & metric_gdf.geometry.notna()].copy()
    metric_gdf = metric_gdf.reset_index(drop=True)

    # Compute metrics
    metric_gdf = compute_metrics(metric_gdf)

    # Merge overlaps into largest
    print("\nMerging overlaps into largest candidate polygon per log (rules: overlap + shape gate)...")
    merged = merge_overlaps_into_largest(metric_gdf)

    # Convert back to original CRS if we reprojected
    if (out_crs is not None) and (merged.crs is not None) and (str(merged.crs) != str(out_crs)):
        merged_out = merged.to_crs(out_crs)
    else:
        merged_out = merged

    # Ensure required fields exist
    for col in ["area_m2", "perim_m", "elong", "compact"]:
        if col not in merged_out.columns:
            merged_out[col] = None

    # Write output
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Shapefile column name length limit can truncate; these are short so OK.
    print("\nWriting:", out_path)
    merged_out.to_file(out_path, driver="ESRI Shapefile")

    print("\nDone.")
    print(f"Input features : {len(gdf0)}")
    print(f"Output features: {len(merged_out)}")
    print("Fields populated: area_m2, perim_m, elong, compact")
    print("\nNext in ArcGIS: Select By Attributes (example): elong > 8 AND area_m2 > 0.5")


if __name__ == "__main__":
    main()
