"""Create self-contained QGIS review projects from log-density benchmark folders.

Run with a Python environment that provides qgis.core.
"""

import argparse
import csv
from pathlib import Path

from qgis.core import (
    QgsApplication,
    QgsFillSymbol,
    QgsLineSymbol,
    QgsMultiBandColorRenderer,
    QgsProject,
    QgsRasterLayer,
    QgsSingleSymbolRenderer,
    QgsVectorLayer,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Folder containing index.csv")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    app = QgsApplication([], False)
    app.initQgis()
    project = QgsProject.instance()
    try:
        for row in rows:
            folder = root / row["folder"]
            target = folder / "review.qgz"
            if target.exists() and not args.overwrite:
                continue
            project.clear()
            for file, name in (
                ("rgb.tif", "RGB"),
                ("wood_score.tif", "U-Net wood score"),
                ("wood_probability_classes_jenks.tif", "Jenks score classes"),
            ):
                layer = QgsRasterLayer(str(folder / file), name)
                if not layer.isValid():
                    raise RuntimeError(folder / file)
                if file == "rgb.tif" and layer.bandCount() >= 3:
                    renderer = QgsMultiBandColorRenderer(layer.dataProvider(), 1, 2, 3)
                    layer.setRenderer(renderer)
                project.addMapLayer(layer)
                project.layerTreeRoot().findLayer(layer.id()).setItemVisibilityChecked(
                    file == "rgb.tif"
                )
            for file, name, color, line in (
                ("deadwood_pools_UNet.shp", "U-Net pools", "30,160,130,100", False),
                ("combined_logs.shp", "Combined candidates", "150,70,190,255", False),
                ("sam_logs.shp", "SAM–GIS merged logs", "0,100,255,255", False),
                ("logs_Unet.shp", "U-Net logs", "255,95,0,255", False),
                ("logs_Unet_centerlines.shp", "U-Net centerlines", "255,95,0,255", True),
                ("sam_centerlines.shp", "SAM–GIS centerlines", "0,100,255,255", True),
                ("combined_centerlines.shp", "Combined centerlines", "150,70,190,255", True),
            ):
                layer = QgsVectorLayer(str(folder / file), name, "ogr")
                if not layer.isValid():
                    raise RuntimeError(folder / file)
                if line:
                    symbol = QgsLineSymbol.createSimple({"line_color": color, "line_width": "0.35"})
                elif file == "deadwood_pools_UNet.shp":
                    symbol = QgsFillSymbol.createSimple({"color": color, "outline_style": "no"})
                else:
                    symbol = QgsFillSymbol.createSimple(
                        {
                            "style": "no",
                            "outline_style": "solid",
                            "outline_color": color,
                            "outline_width": "0.35",
                        }
                    )
                layer.setRenderer(QgsSingleSymbolRenderer(symbol))
                project.addMapLayer(layer)
                project.layerTreeRoot().findLayer(layer.id()).setItemVisibilityChecked(
                    file in ("sam_logs.shp", "logs_Unet.shp")
                )
            rgb = next(l for l in project.mapLayers().values() if l.name() == "RGB")
            project.setCrs(rgb.crs())
            project.viewSettings().setDefaultViewExtent(
                __import__("qgis.core", fromlist=["QgsReferencedRectangle"]).QgsReferencedRectangle(
                    rgb.extent(), rgb.crs()
                )
            )
            if not project.write(str(target)):
                raise RuntimeError(target)
            project.clear()
            if not project.read(str(target)) or any(
                not l.isValid() for l in project.mapLayers().values()
            ):
                raise RuntimeError(f"Invalid project: {target}")
            print("Verified", target, flush=True)
    finally:
        project.clear()


if __name__ == "__main__":
    main()
