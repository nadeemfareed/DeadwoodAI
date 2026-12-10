# DeadwoodAI QGIS plugin

This lightweight QGIS plugin launches the existing DeadwoodAI command-line workflow on a georeferenced GeoTIFF. It does not reimplement SAM, CNN, or GIS processing.

## Requirements

- QGIS 3.30 or newer
- DeadwoodAI installed in a Python environment with the SAM implementation, PyTorch, and the required geospatial dependencies
- A SAM ViT-H checkpoint downloaded with `deadwoodai sam-model download`

## Install

Install the `deadwoodai_qgis` ZIP through **Plugins → Manage and Install Plugins → Install from ZIP**. Then enable **DeadwoodAI Workflow** in the Installed tab.

The plugin is a QGIS front end to the existing `deadwoodai workflow` command. In the plugin dialog, select the Python executable from the environment where DeadwoodAI and its SAM/PyTorch requirements are installed, a georeferenced projected GeoTIFF, and a new or empty output directory. Choose `auto`, `cuda`, or `cpu`, then click **Run processing and analysis**. The plugin streams the log and, when complete, adds the input orthomosaic and available SAM/CNN labels, probability, raw candidates, refined polygons, and centerlines to the QGIS project. The map opens with the imagery, refined polygons, and centerlines visible; intermediate layers remain available in the layer panel.

Before running, verify the selected environment with `deadwoodai doctor` and download the pretrained SAM checkpoint with `deadwoodai sam-model download`. Processing time depends on image extent, resolution, and hardware. The plugin requires internet access only if the SAM checkpoint has not already been downloaded.

## Build the ZIP

From the repository root, run:

```powershell
python scripts/build_qgis_plugin.py
```

The archive is written to `dist/deadwoodai_qgis-0.1.1.zip`.
