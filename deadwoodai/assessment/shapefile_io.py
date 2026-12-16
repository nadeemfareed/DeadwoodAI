"""Write benchmark vectors as UTF-8 shapefiles with explicit DBF field aliases."""
import json
from pathlib import Path

import fiona


def field_names(properties):
    names, used = {}, set()
    for name in properties:
        alias = "cand_id" if name == "candidate_id" else name[:10]
        base, suffix = alias, 1
        while alias.lower() in used:
            alias = base[:10-len(str(suffix))] + str(suffix)
            suffix += 1
        used.add(alias.lower())
        names[name] = alias
    return names


def dbf_type(value):
    kind = value.split(":")[0]
    if kind in ("int", "int32", "int64"):
        return "int:18"
    if kind in ("float", "float32", "float64"):
        return "float:32.15"
    if kind == "str":
        return "str:254"
    if kind == "date":
        return "date"
    raise ValueError(f"Unsupported shapefile field type {value}")


def write_shapefile(source, output):
    """Convert a single vector layer and record any shortened field names."""
    output = Path(output)
    with fiona.open(source) as src:
        schema = src.schema
        names = field_names(schema["properties"])
        geometry = {"MultiPolygon": "Polygon", "MultiLineString": "LineString"}.get(
            schema["geometry"], schema["geometry"])
        properties = {names[k]: dbf_type(v) for k, v in schema["properties"].items()}

        def records():
            for feature in src:
                values = dict(feature.properties)
                for value in values.values():
                    if isinstance(value, str) and len(value.encode("utf-8")) > 254:
                        raise ValueError(f"Text exceeds the DBF limit in {source}")
                yield {"geometry": feature.geometry,
                       "properties": {names[k]: v for k, v in values.items()}}

        with fiona.open(output, "w", driver="ESRI Shapefile",
                        schema={"geometry": geometry, "properties": properties},
                        crs_wkt=src.crs_wkt, encoding="UTF-8") as dst:
            dst.writerecords(records())
    if any(k != v for k, v in names.items()):
        output.with_suffix(".fields.json").write_text(
            json.dumps(names, indent=2) + "\n", encoding="utf-8")
    return names
