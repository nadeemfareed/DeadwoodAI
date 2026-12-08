"""Optional SwinIR-S 2× restoration of georeferenced RGB imagery."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import Affine
from rasterio.windows import Window


def restore_rgb(source: Path, output: Path, weights: Path, architecture: Path, device: str) -> dict:
    import torch

    weights = Path(weights).expanduser().resolve()
    architecture = Path(architecture).expanduser().resolve()
    if not weights.is_file() or not architecture.is_file():
        raise FileNotFoundError("Supply the local SwinIR architecture .py and lightweight 2× .pth files")
    spec = spec_from_file_location("_deadwoodai_swinir", architecture)
    model_module = module_from_spec(spec)
    spec.loader.exec_module(model_module)
    model = model_module.SwinIR(
        upscale=2, in_chans=3, img_size=64, window_size=8, img_range=1.0,
        depths=[6]*4, embed_dim=60, num_heads=[6]*4, mlp_ratio=2,
        upsampler="pixelshuffledirect", resi_connection="1conv",
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["params"])
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    bands = [1, 2, 3]
    with rasterio.open(source) as src:
        if src.count < 3 or src.crs is None:
            raise ValueError("Super-resolution requires a georeferenced raster with RGB in bands 1–3")
        limits = None
        if src.dtypes[0] != "uint8":
            sample = src.read(bands, out_shape=(3, min(src.height, 1024), min(src.width, 1024)), masked=True)
            values = sample.compressed()
            values = values[np.isfinite(values)]
            if not values.size:
                raise ValueError("The source has no valid RGB sample")
            low, high = map(float, np.percentile(values, [0.5, 99.5]))
            limits = [low, high]

        transform = src.transform * Affine.scale(0.5)
        with TemporaryDirectory(dir=output.parent) as staging:
            temporary = Path(staging) / output.name
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
                temporary, "w", driver="GTiff", width=src.width*2, height=src.height*2,
                count=3, dtype="uint8", crs=src.crs, transform=transform,
                compress="deflate", tiled=True, BIGTIFF="IF_SAFER",
            ) as dst, torch.inference_mode():
                dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
                for row in range(0, src.height, 128):
                    for col in range(0, src.width, 128):
                        h, w = min(128, src.height-row), min(128, src.width-col)
                        y0, x0 = max(0, row-32), max(0, col-32)
                        y1, x1 = min(src.height, row+h+32), min(src.width, col+w+32)
                        window = Window(x0, y0, x1-x0, y1-y0)
                        rgb = src.read(bands, window=window)
                        valid = np.all(src.read_masks(bands, window=window) != 0, axis=0)
                        valid &= np.all(np.isfinite(rgb), axis=0)
                        rgb = rgb.astype(np.float32)
                        if limits is None:
                            rgb /= 255
                        else:
                            rgb = np.clip((rgb-low)/max(high-low, 1e-6), 0, 1)
                        rgb[:, ~valid] = 0
                        dy, dx = (row-y0)*2, (col-x0)*2
                        core_mask = valid[row-y0:row-y0+h, col-x0:col-x0+w]
                        mask = core_mask.repeat(2, axis=0).repeat(2, axis=1)
                        result = np.zeros((3, h*2, w*2), dtype=np.uint8)
                        if mask.any():
                            # Upstream reflection padding requires dimensions of at least a window.
                            padded = np.pad(rgb, ((0, 0), (0, max(0, 8-rgb.shape[1])),
                                                  (0, max(0, 8-rgb.shape[2]))), mode="edge")
                            prediction = model(torch.from_numpy(padded)[None].to(device))[0]
                            core = prediction[:, dy:dy+h*2, dx:dx+w*2]
                            result = core.clamp(0, 1).mul(255).round().byte().cpu().numpy()
                            result[:, ~mask] = 0
                        output_window = Window(col*2, row*2, w*2, h*2)
                        dst.write(result, window=output_window)
                        dst.write_mask(mask.astype(np.uint8)*255, window=output_window)
            temporary.replace(output)

    return {
        "model": "SwinIR-S 2x", "scale": 2, "device": device, "output": str(output),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "architecture_sha256": hashlib.sha256(architecture.read_bytes()).hexdigest(),
        "input_percentile_limits": limits,
    }
