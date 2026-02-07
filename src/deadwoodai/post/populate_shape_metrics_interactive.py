import os
import math
import warnings
import geopandas as gpd


def guess_utm_epsg(gdf_wgs84):
    """
    Guess a suitable UTM EPSG based on centroid (expects EPSG:4326).
    """
    c = gdf_wgs84.geometry.unary_union.centroid
    lon, lat = float(c.x), float(c.y)
    zone = int((lon + 180) / 6) + 1
    return 32600 + zone if lat >= 0 else 32700 + zone


def ensure_projected_meters(gdf):
    """
    Ensure geometry is in a projected CRS with meters (UTM guessed if geographic).
    """
    if gdf.crs is None:
        raise ValueError("❌ Input layer has no CRS. Define CRS before running.")

    if gdf.crs.is_geographic:
        epsg = guess_utm_epsg(gdf.to_crs(4326))
        print(f"🔄 Reprojecting to UTM (EPSG:{epsg}) for meter-based geometry...")
        return gdf.to_crs(epsg)

    return gdf


def read_input_vector(path):
    """
    Reads either .shp or .gpkg. For .gpkg, prompts user to select layer if multiple.
    Returns: (gdf, chosen_layer_name_or_None)
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".shp":
        return gpd.read_file(path), None

    if ext == ".gpkg":
        layers = gpd.list_layers(path)
        layer_names = list(layers["name"])

        if len(layer_names) == 0:
            raise ValueError("❌ No layers found in GeoPackage.")

        if len(layer_names) == 1:
            layer = layer_names[0]
            print(f"📦 GeoPackage has one layer: {layer}")
            return gpd.read_file(path, layer=layer), layer

        print("\n📦 GeoPackage layers found:")
        for i, name in enumerate(layer_names, start=1):
            print(f"  {i}. {name}")

        while True:
            choice = input("\nChoose a layer number:\n> ").strip()
            if choice.isdigit():
                idx = int(choice)
                if 1 <= idx <= len(layer_names):
                    layer = layer_names[idx - 1]
                    return gpd.read_file(path, layer=layer), layer
            print("⚠️ Invalid choice. Enter a valid layer number.")

    raise ValueError("❌ Unsupported input type. Please provide a .gpkg or .shp file.")


def safe_to_shapefile(gdf, out_shp):
    """
    Writes a shapefile with warnings suppressed (field truncation warnings, etc).
    """
    out_dir = os.path.dirname(out_shp)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gdf.to_file(out_shp, driver="ESRI Shapefile")


def main():
    print("\n=== DeadwoodSeg | GPKG/Shape → SHP → Shape Metrics Generator ===\n")

    in_path = input("Enter full path to input .gpkg (or .shp):\n> ").strip().strip('"')

    if not os.path.exists(in_path):
        raise FileNotFoundError(f"❌ File not found:\n{in_path}")

    gdf, layer = read_input_vector(in_path)

    if gdf.empty:
        raise ValueError("❌ Input layer contains 0 features.")

    # Ensure projected CRS in meters
    gdf = ensure_projected_meters(gdf)

    # If input is GPKG, first convert to shapefile
    ext = os.path.splitext(in_path)[1].lower()
    base_noext = os.path.splitext(in_path)[0]

    if ext == ".gpkg":
        # include layer name in output to avoid confusion if multiple layers
        layer_suffix = f"_{layer}" if layer else ""
        out_converted = base_noext + f"{layer_suffix}_converted.shp"
        safe_to_shapefile(gdf, out_converted)
        print(f"\n✅ Converted shapefile written to:\n{out_converted}")
        base_for_outputs = os.path.splitext(out_converted)[0]
    else:
        base_for_outputs = base_noext

    # Ensure fields exist
    for f in ["area_m2", "perim_m", "elong", "compact"]:
        if f not in gdf.columns:
            gdf[f] = None

    pi = math.pi
    areas, perims, elongs, compacts = [], [], [], []

    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            areas.append(None)
            perims.append(None)
            elongs.append(None)
            compacts.append(None)
            continue

        a = geom.area
        p = geom.length

        if a <= 0 or p <= 0:
            areas.append(None)
            perims.append(None)
            elongs.append(None)
            compacts.append(None)
            continue

        areas.append(float(a))
        perims.append(float(p))
        elongs.append(float((p * p) / (4 * pi * a)))
        compacts.append(float((4 * pi * a) / (p * p)))

    gdf["area_m2"] = areas
    gdf["perim_m"] = perims
    gdf["elong"] = elongs
    gdf["compact"] = compacts

    out_metrics = base_for_outputs + "_metrics.shp"
    out_candidates = base_for_outputs + "_downed_woody_candidates.shp"

    safe_to_shapefile(gdf, out_metrics)
    print(f"\n✅ Metrics written to:\n{out_metrics}")

    # Select downed woody debris candidates
    # (keep your thresholds exactly as before)
    candidates = gdf[(gdf["elong"] > 8) & (gdf["area_m2"] > 0.5)]

    if len(candidates) > 0:
        safe_to_shapefile(candidates, out_candidates)
        print(f"🌲 Downed woody debris candidates saved to:\n{out_candidates}")
        print(f"🌲 Count: {len(candidates)}")
    else:
        print("⚠️ No features passed elongation/area thresholds.")

    print("\n🎯 Done. Open results in ArcGIS/QGIS and validate visually.\n")


if __name__ == "__main__":
    main()
