from __future__ import annotations

import json
import os
import re
from pathlib import Path

from qgis.PyQt.QtCore import QProcess, QProcessEnvironment, QTimer
from qgis.PyQt.QtGui import QIcon, QTextCursor
from qgis.PyQt.QtWidgets import (
    QAction,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)
from qgis.core import QgsProject, QgsRasterLayer, QgsVectorLayer


def _qt_enum(owner, scoped_name, member, legacy_name):
    scoped_enum = getattr(owner, scoped_name, None)
    if scoped_enum is not None:
        return getattr(scoped_enum, member)
    return getattr(owner, legacy_name)


PROCESS_NOT_RUNNING = _qt_enum(QProcess, "ProcessState", "NotRunning", "NotRunning")
PROCESS_MERGED_CHANNELS = _qt_enum(
    QProcess, "ProcessChannelMode", "MergedChannels", "MergedChannels"
)
PROCESS_NORMAL_EXIT = _qt_enum(QProcess, "ExitStatus", "NormalExit", "NormalExit")


class DeadwoodAIPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.action = None
        self.dialog = None

    def initGui(self):
        self.action = self._create_action()
        self.iface.addPluginToMenu("DeadwoodAI", self.action)

    def _create_action(self):
        action = QAction(
            QIcon(str(Path(__file__).with_name("icon.svg"))),
            "DeadwoodAI Workflow",
            self.iface.mainWindow(),
        )
        action.triggered.connect(self.run)
        self.action = action
        return action

    def unload(self):
        if self.dialog is not None and self.dialog.process.state() != PROCESS_NOT_RUNNING:
            self.dialog.process.terminate()
            if not self.dialog.process.waitForFinished(5000):
                self.dialog.process.kill()
                self.dialog.process.waitForFinished(1000)
        if self.action is not None:
            self.iface.removePluginMenu("DeadwoodAI", self.action)

    def run(self):
        if self.dialog is None:
            self.dialog = WorkflowDialog(self.iface)
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()


class WorkflowDialog(QDialog):
    def __init__(self, iface):
        super().__init__(iface.mainWindow())
        self.iface = iface
        self.process = QProcess(self)
        self.process.setProcessChannelMode(PROCESS_MERGED_CHANNELS)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self._input_path = None
        self._output_path = None

        self.setWindowTitle("DeadwoodAI Workflow")
        self.setMinimumWidth(660)

        self.python_edit = QLineEdit(os.environ.get("DEADWOODAI_PYTHON", ""))
        self.python_edit.setPlaceholderText("Python executable in the DeadwoodAI environment")
        self.python_browse = QPushButton("Browse…")
        self.python_browse.clicked.connect(self._browse_python)

        self.image_edit = QLineEdit()
        self.image_edit.setPlaceholderText("Georeferenced projected GeoTIFF")
        self.image_browse = QPushButton("Browse…")
        self.image_browse.clicked.connect(self._browse_image)
        self.image_edit.textChanged.connect(self._suggest_output)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("New or empty output directory")
        self.output_browse = QPushButton("Browse…")
        self.output_browse.clicked.connect(self._browse_output)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cuda", "cpu"])
        self.load_layers = QCheckBox(
            "Load source imagery and workflow layers into QGIS on completion"
        )
        self.load_layers.setChecked(True)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Workflow output will appear here.")
        self.log.document().setMaximumBlockCount(10000)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status = QLabel(
            "SAM, PyTorch, and DeadwoodAI must be installed in the selected Python environment."
        )
        self.status.setWordWrap(True)

        self.run_button = QPushButton("Run processing and analysis")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.close_button = QPushButton("Close")
        self.run_button.clicked.connect(self._start)
        self.cancel_button.clicked.connect(self._cancel)
        self.close_button.clicked.connect(self.close)

        form = QFormLayout()
        form.addRow("Python executable", self._with_button(self.python_edit, self.python_browse))
        form.addRow("Input orthomosaic", self._with_button(self.image_edit, self.image_browse))
        form.addRow("Output directory", self._with_button(self.output_edit, self.output_browse))
        form.addRow("Compute device", self.device_combo)

        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.cancel_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.load_layers)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addWidget(self.log, 1)
        layout.addLayout(buttons)

    @staticmethod
    def _with_button(edit, button):
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        row.addWidget(button)
        return row

    def _browse_python(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Python executable",
            self.python_edit.text() or os.path.expanduser("~"),
            "Python executable (python.exe);;All files (*.*)",
        )
        if path:
            self.python_edit.setText(path)

    def _browse_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select orthomosaic",
            self.image_edit.text() or os.path.expanduser("~"),
            "GeoTIFF (*.tif *.tiff);;All files (*.*)",
        )
        if path:
            self.image_edit.setText(path)

    def _browse_output(self):
        base = str(Path(self.output_edit.text()).parent) if self.output_edit.text() else os.path.expanduser("~")
        path = QFileDialog.getExistingDirectory(self, "Select output parent folder", base)
        if path:
            suggested = Path(self.image_edit.text()).stem if self.image_edit.text() else "site"
            self.output_edit.setText(str(Path(path) / f"{suggested}_deadwoodai"))

    def _suggest_output(self, image_path):
        if image_path and not self.output_edit.text():
            image = Path(image_path)
            self.output_edit.setText(str(image.with_name(f"{image.stem}_deadwoodai")))

    def _start(self):
        python_text = self.python_edit.text().strip()
        image_text = self.image_edit.text().strip()
        output_text = self.output_edit.text().strip()

        if not python_text:
            self._error("Select the Python executable from the environment where DeadwoodAI is installed.")
            return
        if not image_text:
            self._error("Select an input GeoTIFF.")
            return
        if not output_text:
            self._error("Select an output directory.")
            return

        python = Path(python_text).expanduser()
        image = Path(image_text).expanduser()
        output = Path(output_text).expanduser()
        if not output.is_absolute():
            output = image.parent / output
        try:
            python = python.resolve(strict=True)
            image = image.resolve(strict=True)
            output = output.resolve(strict=False)
        except OSError as exc:
            self._error(f"Could not resolve a selected path: {exc}")
            return

        if not python.is_file():
            self._error("The selected Python executable does not exist.")
            return
        if not image.is_file():
            self._error("Select an existing input GeoTIFF.")
            return
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            self._error(
                "The output directory must be new or empty. "
                "Choose another path to protect existing results."
            )
            return

        self._input_path = image
        self._output_path = output
        self.output_edit.setText(str(output))

        arguments = [
            "-m",
            "deadwoodai",
            "workflow",
            "--input",
            str(image),
            "--output",
            str(output),
            "--device",
            self.device_combo.currentText(),
        ]

        env = QProcessEnvironment.systemEnvironment()
        existing_path = env.value("PATH")
        env_parts = [python.parent]
        if os.name == "nt":
            env_parts.extend(
                [
                    python.parent / "Scripts",
                    python.parent / "Library" / "bin",
                    python.parent / "Library" / "usr" / "bin",
                    python.parent / "Library" / "mingw-w64" / "bin",
                ]
            )
        env_path = os.pathsep.join([str(part) for part in env_parts] + [existing_path])
        env.insert("PATH", env_path)
        if os.name == "nt":
            gdal_data = python.parent / "Library" / "share" / "gdal"
            proj_data = python.parent / "Library" / "share" / "proj"
            if gdal_data.is_dir():
                env.insert("GDAL_DATA", str(gdal_data))
            if proj_data.is_dir():
                env.insert("PROJ_DATA", str(proj_data))
                env.insert("PROJ_LIB", str(proj_data))
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(image.parent))

        self.log.clear()
        self.progress.setValue(0)
        self.status.setText("Starting DeadwoodAI…")
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.process.start(str(python), arguments)
        if not self.process.waitForStarted(5000):
            self.run_button.setEnabled(True)
            self.cancel_button.setEnabled(False)
            self.status.setText("Could not start the selected Python executable.")
            self.log.appendPlainText(self.process.errorString())

    def _read_output(self):
        chunk = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not chunk:
            return
        cursor = self.log.textCursor()
        end_position = getattr(QTextCursor, "End", None)
        if end_position is None:
            end_position = QTextCursor.MoveOperation.End
        cursor.movePosition(end_position)
        self.log.setTextCursor(cursor)
        self.log.insertPlainText(chunk)
        self.log.ensureCursorVisible()
        self._update_progress(chunk)

    def _update_progress(self, chunk):
        patterns = (
            r"tile\s+(\d+)\s*/\s*(\d+)",
            r"Rows:\s*(\d+)%",
            r"Epoch\s+(\d+)\s*/\s*(\d+)",
        )
        for pattern in patterns:
            matches = list(re.finditer(pattern, chunk, flags=re.IGNORECASE))
            if not matches:
                continue
            match = matches[-1]
            if pattern.startswith(r"Rows"):
                percent = int(match.group(1))
            else:
                percent = round(100 * int(match.group(1)) / max(1, int(match.group(2))))
            self.progress.setValue(max(0, min(100, percent)))
            return

    def _cancel(self):
        if self.process.state() != PROCESS_NOT_RUNNING:
            self.status.setText("Stopping workflow…")
            self.cancel_button.setEnabled(False)
            self.process.terminate()
            QTimer.singleShot(5000, self._kill_if_running)

    def _kill_if_running(self):
        if self.process.state() != PROCESS_NOT_RUNNING:
            self.process.kill()

    def _finished(self, exit_code, exit_status):
        self._read_output()
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if exit_code != 0 or exit_status != PROCESS_NORMAL_EXIT:
            self.status.setText(
                f"Workflow stopped or failed (exit code {exit_code}). "
                "See the log for details."
            )
            return

        self.progress.setValue(100)
        if self.load_layers.isChecked() and self._output_path is not None:
            loaded = self._load_result_layers(self._input_path, self._output_path)
            self.status.setText(
                f"Processing and analysis complete. Added {loaded} layers to QGIS."
            )
        else:
            self.status.setText("Processing and analysis complete.")

    @staticmethod
    def _manifest_path(value, output):
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = output / path
        return path

    @staticmethod
    def _find_loaded_layer(path):
        candidate = str(path.resolve()).casefold()
        for existing in QgsProject.instance().mapLayers().values():
            source = existing.source().split("|")[0]
            try:
                if str(Path(source).resolve()).casefold() == candidate:
                    return existing
            except (OSError, ValueError):
                continue
        return None

    def _load_result_layers(self, input_image, output):
        """Load source imagery and useful workflow products into the open project."""
        project = QgsProject.instance()
        layer_specs = []
        if input_image is not None:
            input_image = Path(input_image)
            layer_specs.append(
                (input_image, "raster", f"Input imagery — {input_image.stem}", True)
            )

        manifest_path = output / "workflow_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self.log.appendPlainText(f"Could not read workflow manifest: {exc}")
                manifest = {}
        else:
            manifest = {}

        sam = manifest.get("sam", {})
        cnn = manifest.get("cnn", {})
        raw = manifest.get("raw_combined", {})
        outputs = manifest.get("outputs", {})
        for value, kind, label, visible in (
            (
                sam.get("selected_log_vector"),
                "vector",
                "SAM-selected log labels",
                False,
            ),
            (
                outputs.get("training_label_raster"),
                "raster",
                "CNN training labels",
                False,
            ),
            (
                cnn.get("probability_raster") or outputs.get("wood_probability_raster"),
                "raster",
                "CNN wood probability",
                False,
            ),
            (
                outputs.get("cnn_wood_score_classes"),
                "raster",
                "CNN wood score classes",
                False,
            ),
            (
                outputs.get("cnn_refined_log_polygons"),
                "vector",
                "CNN refined log polygons",
                False,
            ),
            (
                outputs.get("cnn_refined_centerlines"),
                "vector",
                "CNN log centerlines",
                False,
            ),
            (
                raw.get("vector_gpkg")
                or outputs.get("unrefined_combined_candidates_gpkg"),
                "vector",
                "Raw SAM + CNN candidates",
                False,
            ),
            (
                outputs.get("refined_log_polygons_shp"),
                "vector",
                "Refined deadwood polygons",
                True,
            ),
            (
                outputs.get("refined_centerlines_shp"),
                "vector",
                "Deadwood centerlines",
                True,
            ),
        ):
            if value:
                layer_specs.append(
                    (self._manifest_path(value, output), kind, label, visible)
                )

        # Support completed/partial runs whose manifest lacks output keys.
        fallbacks = (
            (Path("cnn/training/labels"), "raster", "CNN training labels", False),
            (Path("cnn/wood_probability.tif"), "raster", "CNN wood probability", False),
            (
                Path("outputs/raw/sam_cnn_candidates.gpkg"),
                "vector",
                "Raw SAM + CNN candidates",
                False,
            ),
            (
                Path("outputs/refined/logs_merged_straightened.shp"),
                "vector",
                "Refined deadwood polygons",
                True,
            ),
            (
                Path("outputs/refined/logs_centerlines.shp"),
                "vector",
                "Deadwood centerlines",
                True,
            ),
        )
        known_paths = {str(path.resolve()).casefold() for path, _, _, _ in layer_specs}
        for relpath, kind, label, visible in fallbacks:
            if relpath.name == "labels":
                labels_dir = output / relpath
                if labels_dir.is_dir():
                    for label_raster in sorted(labels_dir.glob("*/labels.tif")):
                        if str(label_raster.resolve()).casefold() not in known_paths:
                            layer_specs.append((label_raster, kind, label, visible))
                continue
            path = output / relpath
            if path.is_file() and str(path.resolve()).casefold() not in known_paths:
                layer_specs.append((path, kind, label, visible))

        loaded = 0
        source_raster_layer = None
        for path, kind, label, visible in layer_specs:
            if not path.is_file():
                continue
            existing_layer = self._find_loaded_layer(path)
            if existing_layer is not None:
                self.log.appendPlainText(f"Already in QGIS: {path.name}")
                if (
                    input_image is not None
                    and str(path.resolve()).casefold()
                    == str(input_image.resolve()).casefold()
                ):
                    source_raster_layer = existing_layer
                continue
            if kind == "raster":
                layer = QgsRasterLayer(str(path), label, "gdal")
            else:
                layer = QgsVectorLayer(str(path), label, "ogr")
            if layer.isValid():
                project.addMapLayer(layer)
                tree_layer = project.layerTreeRoot().findLayer(layer.id())
                if tree_layer is not None:
                    tree_layer.setItemVisibilityChecked(visible)
                loaded += 1
                self.log.appendPlainText(f"Added to QGIS: {label}")
                if (
                    input_image is not None
                    and str(path.resolve()).casefold()
                    == str(input_image.resolve()).casefold()
                ):
                    source_raster_layer = layer
            else:
                self.log.appendPlainText(f"Could not load output layer: {path}")

        if source_raster_layer is not None and hasattr(self.iface, "mapCanvas"):
            canvas = self.iface.mapCanvas()
            canvas.setExtent(source_raster_layer.extent())
            canvas.refresh()
        return loaded

    def _error(self, message):
        QMessageBox.warning(self, "DeadwoodAI Workflow", message)

    def closeEvent(self, event):
        if self.process.state() != PROCESS_NOT_RUNNING:
            QMessageBox.information(
                self,
                "Workflow is running",
                "Cancel the workflow and wait for it to stop before closing this dialog.",
            )
            event.ignore()
            return
        event.accept()
