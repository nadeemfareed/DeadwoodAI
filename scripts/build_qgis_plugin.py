from __future__ import annotations

import argparse
import configparser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the DeadwoodAI QGIS plugin ZIP.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist"),
        help="Directory for the plugin ZIP (default: ./dist).",
    )
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    plugin_dir = repository_root / "qgis_plugin" / "deadwoodai_qgis"
    metadata_path = plugin_dir / "metadata.txt"
    if not metadata_path.is_file():
        parser.error(f"Plugin metadata is missing: {metadata_path}")

    metadata = configparser.ConfigParser()
    metadata.read(metadata_path, encoding="utf-8")
    name = metadata.get("general", "name", fallback="DeadwoodAI QGIS")
    version = metadata.get("general", "version", fallback="0.0.0")
    safe_name = "deadwoodai_qgis"

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / f"{safe_name}-{version}.zip"

    files = sorted(
        path for path in plugin_dir.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    required = {"__init__.py", "metadata.txt", "plugin.py", "icon.svg"}
    present = {path.name for path in files}
    missing = sorted(required - present)
    if missing:
        parser.error(f"Plugin package is missing required files: {', '.join(missing)}")

    if archive.exists():
        parser.error(f"Refusing to overwrite existing archive: {archive}")

    license_path = repository_root / "LICENSE"
    if not license_path.is_file():
        parser.error(f"Project license is missing: {license_path}")
    readme_path = repository_root / "qgis_plugin" / "README.md"
    if not readme_path.is_file():
        parser.error(f"Plugin README is missing: {readme_path}")

    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zip_file:
        for path in files:
            zip_file.write(path, Path(safe_name) / path.relative_to(plugin_dir))
        zip_file.write(license_path, Path(safe_name) / "LICENSE")
        zip_file.write(readme_path, Path(safe_name) / "README.md")

    print(f"Built {name} {version}: {archive}")
    print(f"Included {len(files) + 2} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
