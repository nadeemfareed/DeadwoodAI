"""CPU-default training, validation and tiled inference for WoodUNet."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import uuid
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset

from .features import FEATURE_RECIPES, feature_channels
from .labels import UNKNOWN, load_dataset, rgb_bands
from .model import WoodUNet, masked_gce


class WoodPatches(Dataset):
    def __init__(self, scenes, tile_size, *, augment=False, seed=0, pseudo_weight=0.5,
                 max_tiles=None, feature_recipe="rgb"):
        if feature_recipe not in FEATURE_RECIPES:
            raise ValueError(f"Unknown feature recipe: {feature_recipe}")
        self.scenes = scenes
        self.tile_size = tile_size
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.pseudo_weight = pseudo_weight
        self.feature_recipe = feature_recipe
        patches = []
        patch_counts = []
        counts = np.zeros(2, dtype=np.int64)
        for index, scene in enumerate(scenes):
            with rasterio.open(scene["image"]) as image, rasterio.open(scene["labels"]) as labels:
                rgb_bands(image)
                if (image.shape, image.crs, image.transform) != (
                    labels.shape, labels.crs, labels.transform
                ) or labels.count != 1:
                    raise ValueError("Image and label grids must match exactly")
                for row in range(0, labels.height, tile_size):
                    for col in range(0, labels.width, tile_size):
                        window = Window(col, row, min(tile_size, labels.width-col),
                                        min(tile_size, labels.height-row))
                        target = labels.read(1, window=window)
                        if not np.isin(target, [0, 1, UNKNOWN]).all():
                            raise ValueError("Label rasters may contain only 0, 1 and 255")
                        pixel_counts = np.asarray(
                            [np.count_nonzero(target == value) for value in (0, 1)],
                            dtype=np.int64,
                        )
                        counts += pixel_counts
                        if np.any(target != UNKNOWN):
                            patches.append((index, row, col))
                            patch_counts.append(pixel_counts)
        self.available_tile_count = len(patches)
        self.available_class_counts = counts.tolist()
        if max_tiles is not None and len(patches) > max_tiles:
            if max_tiles < 2:
                raise ValueError("max_tiles must be at least 2")
            rng = np.random.default_rng(seed)
            counts_by_tile = np.asarray(patch_counts, dtype=np.int64)
            selected = set()
            # Reserve half the budget for patches containing each class. A patch
            # containing both classes can serve both groups; remaining slots are
            # sampled from all labeled patches with a reproducible seed.
            quotas = (max_tiles // 2, max_tiles - max_tiles // 2)
            for class_index, quota in enumerate(quotas):
                candidates = np.flatnonzero(counts_by_tile[:, class_index] > 0)
                candidates = np.asarray([i for i in candidates if i not in selected])
                take = min(quota, len(candidates))
                if take:
                    selected.update(rng.choice(candidates, size=take, replace=False).tolist())
            if len(selected) < max_tiles:
                remaining = np.asarray([i for i in range(len(patches)) if i not in selected])
                take = min(max_tiles - len(selected), len(remaining))
                if take:
                    selected.update(rng.choice(remaining, size=take, replace=False).tolist())
            chosen = sorted(selected)
            patches = [patches[i] for i in chosen]
            selected_counts = counts_by_tile[chosen].sum(axis=0)
        else:
            selected_counts = counts
        self.patches = patches
        self.class_counts = selected_counts.tolist()
        self.used_tile_count = len(patches)

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        scene_index, row, col = self.patches[index]
        scene = self.scenes[scene_index]
        window = Window(col, row, self.tile_size, self.tile_size)
        with rasterio.open(scene["image"]) as src:
            image = src.read(scene["rgb_bands"], window=window, boundless=True, fill_value=0)
        with rasterio.open(scene["labels"]) as src:
            labels = src.read(1, window=window, boundless=True, fill_value=UNKNOWN)
        if self.augment:
            rng = np.random.default_rng(self.seed + self.epoch * 1000003 + index)
            rotations = int(rng.integers(4))
            image = np.rot90(image, rotations, axes=(1, 2))
            labels = np.rot90(labels, rotations)
            if rng.random() < 0.5:
                image, labels = image[:, :, ::-1], labels[:, ::-1]
        image = feature_channels(image, self.feature_recipe)
        weights = np.ones(labels.shape, dtype=np.float32)
        background_weight = float(scene.get("background_weight", 1.0))
        if not 0 < background_weight <= 1:
            raise ValueError("background_weight must lie in (0, 1]")
        weights[labels == 0] = background_weight
        if scene["label_source"] == "pseudo":
            weights[labels == 1] = self.pseudo_weight
        weights[labels == UNKNOWN] = 0
        return (
            torch.from_numpy(image.copy()),
            torch.from_numpy(labels.copy()).long(),
            torch.from_numpy(weights),
        )


def evaluate(model, loader, device):
    """Evaluate only independently reviewed, annotated pixels."""
    model.eval()
    tp = fp = fn = tn = 0
    with torch.inference_mode():
        for image, labels, _ in loader:
            predicted = model(image.to(device)).argmax(1).cpu()
            valid = labels != UNKNOWN
            tp += int(((predicted == 1) & (labels == 1) & valid).sum())
            fp += int(((predicted == 1) & (labels == 0) & valid).sum())
            fn += int(((predicted == 0) & (labels == 1) & valid).sum())
            tn += int(((predicted == 0) & (labels == 0) & valid).sum())
    return dict(wood_iou=tp / max(tp+fp+fn, 1),
                wood_precision=tp / max(tp+fp, 1), wood_recall=tp / max(tp+fn, 1),
                wood_f1=2*tp / max(2*tp+fp+fn, 1),
                true_positive=tp, false_positive=fp, false_negative=fn, true_negative=tn)


def atomic_save(checkpoint, path):
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.partial")
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def train(dataset_path, output, *, epochs=20, tile_size=256, batch_size=4,
          base_channels=16, learning_rate=0.001, q=0.7, pseudo_weight=0.5,
          device="cpu", seed=0, resume=None, pseudo_only=False, max_tiles=None,
          feature_recipe="rgb"):
    if epochs < 1 or tile_size < 32 or batch_size < 1:
        raise ValueError("Use positive epochs/batch size and tile_size >= 32")
    if not math.isfinite(learning_rate) or learning_rate <= 0 or not 0 <= q <= 1:
        raise ValueError("Use a positive finite learning rate and q in [0, 1]")
    if not 0 < pseudo_weight <= 1:
        raise ValueError("pseudo_weight must lie in (0, 1]")
    if max_tiles is not None and max_tiles < 2:
        raise ValueError("max_tiles must be at least 2 when set")
    if feature_recipe not in FEATURE_RECIPES:
        raise ValueError(f"Unknown feature recipe: {feature_recipe}")
    dataset_path = Path(dataset_path).resolve()
    output = Path(output).resolve()
    data = load_dataset(dataset_path)
    training = [scene for scene in data["scenes"] if scene["split"] == "train"]
    validation = [scene for scene in data["scenes"] if scene["split"] == "validation"]
    if pseudo_only:
        if not training or validation or any(scene["split"] == "test" for scene in data["scenes"]):
            raise ValueError("Pseudo-only training requires training scenes only; no validation/test split")
        if any(scene["label_source"] != "pseudo" for scene in training):
            raise ValueError("Pseudo-only mode accepts only pseudo-labeled training scenes")
    elif not training or not validation:
        raise ValueError("Training requires train and independently reviewed validation partitions")
    if not pseudo_only and any(scene["label_source"] != "reviewed" for scene in validation):
        raise ValueError("Validation labels must be independently reviewed")
    train_data = WoodPatches(training, tile_size, augment=True, seed=seed,
                             pseudo_weight=pseudo_weight, max_tiles=max_tiles,
                             feature_recipe=feature_recipe)
    val_data = None if pseudo_only else WoodPatches(
        validation, tile_size, feature_recipe=feature_recipe
    )
    if min(train_data.class_counts) == 0:
        raise ValueError("Training labels need both wood and background pixels in the selected tiles")
    if val_data is not None and min(val_data.class_counts) == 0:
        raise ValueError("Train and validation splits each need wood and background pixels")
    configuration = dict(
        architecture="wood_unet_v1", base_channels=base_channels, tile_size=tile_size,
        feature_recipe=feature_recipe, input_channels=len(FEATURE_RECIPES[feature_recipe]),
        batch_size=batch_size, learning_rate=learning_rate, q=q, pseudo_weight=pseudo_weight,
        seed=seed, max_tiles=max_tiles,
        dataset_sha256=hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
    )
    if pseudo_only:
        configuration["training_mode"] = "sam_pseudo_only_no_independent_validation"
    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    target = torch.device(device)
    model = WoodUNet(base_channels, in_channels=configuration["input_channels"]).to(target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history, start_epoch, best_iou = [], 0, -1.0
    if resume is not None:
        if Path(resume).resolve().parent != output:
            raise ValueError("Resume in the checkpoint's original training output directory")
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        if checkpoint["configuration"] != configuration:
            raise ValueError("Resume configuration or dataset differs from the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        start_epoch = checkpoint["completed_epoch"]
        if epochs <= start_epoch:
            raise ValueError("epochs must exceed the checkpoint's completed epoch count")
        best_iou = checkpoint["best_wood_iou"] if not pseudo_only else -1.0
        output.mkdir(parents=True, exist_ok=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
    run_metadata = dict(
        configuration=configuration, dataset=str(dataset_path), device=str(target),
        label_policy="wood interior=1; supplied/optional provisional boundary background=0; other pixels=255/ignored",
        validation_policy=(
            "not performed; SAM-derived pseudo-labels come from the same imagery; "
            "no independent accuracy estimate"
            if pseudo_only else
            data.get("split_strategy", "site") +
            " split; reviewed annotations; metrics on annotated pixels"
        ),
        training_class_pixels=train_data.class_counts,
        validation_class_pixels=None if val_data is None else val_data.class_counts,
        training_tiles_available=train_data.available_tile_count,
        training_tiles_used=train_data.used_tile_count,
        dataset_manifest=data,
    )
    (output / "training_manifest.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    val_loader = None if val_data is None else DataLoader(val_data, batch_size=batch_size, num_workers=0)
    for epoch in range(start_epoch, epochs):
        torch.manual_seed(seed + epoch)
        train_data.epoch = epoch
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                            num_workers=0, generator=generator)
        model.train()
        loss_sum, batches = 0.0, 0
        for image, labels, weights in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(image.to(target))
            loss = masked_gce(logits, labels.to(target), weights.to(target), q=q)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            batches += 1
        training_loss = loss_sum / max(batches, 1)
        metrics = {} if pseudo_only else evaluate(model, val_loader, target)
        history.append(dict(epoch=epoch+1, training_loss=training_loss, **metrics))
        improved = not pseudo_only and metrics["wood_iou"] > best_iou
        if not pseudo_only:
            best_iou = max(best_iou, metrics["wood_iou"])
        checkpoint = dict(
            configuration=configuration, model=model.state_dict(), optimizer=optimizer.state_dict(),
            completed_epoch=epoch+1,
            best_wood_iou=None if pseudo_only else best_iou, history=history,
        )
        if improved:
            atomic_save(checkpoint, output / "best_model.pt")
        atomic_save(checkpoint, output / "last_model.pt")
        with (output / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        if pseudo_only:
            print(f"Epoch {epoch+1}/{epochs}: pseudo-label training loss="
                  f"{history[-1]['training_loss']:.4f} (no validation metrics)", flush=True)
        else:
            print(f"Epoch {epoch+1}/{epochs}: loss={history[-1]['training_loss']:.4f}, "
                  f"reviewed validation wood IoU={metrics['wood_iou']:.4f}", flush=True)
    return output / "last_model.pt"


def predict(image_path, checkpoint_path, output, *, device="cpu", tile_size=256, halo=32):
    if tile_size < 32 or halo < 0:
        raise ValueError("Use tile_size >= 32 and a nonnegative halo")
    output = Path(output).resolve()
    if output.exists() or output == Path(image_path).resolve():
        raise FileExistsError(f"Choose a new output path: {output}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["configuration"]
    if config["architecture"] != "wood_unet_v1":
        raise ValueError("Unsupported CNN checkpoint architecture")
    feature_recipe = config.get("feature_recipe", "rgb")
    if feature_recipe not in FEATURE_RECIPES:
        raise ValueError(f"Checkpoint uses unsupported feature recipe: {feature_recipe}")
    input_channels = config.get("input_channels", len(FEATURE_RECIPES[feature_recipe]))
    if input_channels != len(FEATURE_RECIPES[feature_recipe]):
        raise ValueError("Checkpoint feature recipe and input channel count disagree")
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = WoodUNet(config["base_channels"], in_channels=input_channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.stem}.{uuid.uuid4().hex}.partial.tif")
    try:
        with rasterio.open(image_path) as src:
            indexes = rgb_bands(src)
            profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                           dtype="float32", crs=src.crs, transform=src.transform, nodata=np.nan,
                           tiled=True, compress="deflate", BIGTIFF="IF_SAFER")
            with rasterio.open(temporary, "w", **profile) as dst, torch.inference_mode():
                dst.set_band_description(1, "wood_probability")
                dst.update_tags(feature_recipe=feature_recipe,
                                input_channels=",".join(FEATURE_RECIPES[feature_recipe]))
                for row in range(0, src.height, tile_size):
                    for col in range(0, src.width, tile_size):
                        height, width = min(tile_size, src.height-row), min(tile_size, src.width-col)
                        context = Window(col-halo, row-halo, max(width+2*halo, 32),
                                         max(height+2*halo, 32))
                        rgb = src.read(indexes, window=context, boundless=True, fill_value=0)
                        features = feature_channels(rgb, feature_recipe)
                        tensor = torch.from_numpy(features).unsqueeze(0).to(device)
                        probability = model(tensor).softmax(1)[0, 1].cpu().numpy()
                        probability = probability[halo:halo+height, halo:halo+width].copy()
                        window = Window(col, row, width, height)
                        valid = np.all(src.read_masks(indexes, window=window) > 0, axis=0)
                        probability[~valid] = np.nan
                        dst.write(probability, 1, window=window)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output

def _blend_starts(length, core, stride):
    if length <= core:
        return [0]
    positions = list(range(0, length-core+1, stride))
    if positions[-1] != length-core:
        positions.append(length-core)
    return positions


def predict_blended(image_path, checkpoint_path, output, *, device="cpu",
                    core=256, stride=192, halo=64):
    """Predict with overlapping cores and normalized cosine weights in row strips."""
    if core < 32 or not 0 < stride <= core or halo < 0:
        raise ValueError("Use core >= 32, 0 < stride <= core and halo >= 0")
    output = Path(output).resolve()
    if output.exists() or output == Path(image_path).resolve():
        raise FileExistsError(f"Choose a new output path: {output}")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = saved["configuration"]
    if config["architecture"] != "wood_unet_v1":
        raise ValueError("Unsupported CNN checkpoint architecture")
    recipe = config.get("feature_recipe", "rgb")
    if recipe not in FEATURE_RECIPES:
        raise ValueError(f"Unsupported checkpoint feature recipe: {recipe}")
    channels = len(FEATURE_RECIPES[recipe])
    if config.get("input_channels", channels) != channels:
        raise ValueError("Checkpoint feature recipe and input channel count disagree")
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = WoodUNet(config["base_channels"], in_channels=channels).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.stem}.{uuid.uuid4().hex}.partial.tif")
    taper = np.maximum(np.hanning(core+2)[1:-1], .1).astype("float32")
    weights = taper[:, None] * taper[None, :]
    try:
        with rasterio.open(image_path) as src, torch.inference_mode():
            bands = rgb_bands(src)
            profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                           dtype="float32", crs=src.crs, transform=src.transform, nodata=np.nan,
                           tiled=True, compress="deflate", BIGTIFF="IF_SAFER")
            ys = _blend_starts(src.height, core, stride)
            xs = _blend_starts(src.width, core, stride)
            strip = min(core, src.height)
            accum = np.zeros((strip, src.width), "float32")
            norm = np.zeros_like(accum)
            with rasterio.open(temporary, "w", **profile) as dst:
                dst.set_band_description(1, "Cosine-blended wood score")
                dst.update_tags(feature_recipe=recipe, core_px=core, stride_px=stride,
                                halo_px=halo, blending="normalized cosine")
                for yi, y in enumerate(ys):
                    for x in xs:
                        h, w = min(core, src.height-y), min(core, src.width-x)
                        win = Window(x, y, w, h)
                        valid = np.all(src.read_masks(bands, window=win) > 0, axis=0)
                        if not valid.any():
                            continue
                        context = Window(x-halo, y-halo, core+2*halo, core+2*halo)
                        rgb = src.read(bands, window=context, boundless=True, fill_value=0)
                        tensor = torch.from_numpy(feature_channels(rgb, recipe)).unsqueeze(0).to(device)
                        p = model(tensor).softmax(1)[0, 1, halo:halo+h, halo:halo+w].cpu().numpy()
                        weight = weights[:h, :w] * valid
                        accum[:h, x:x+w] += p * weight
                        norm[:h, x:x+w] += weight
                    count = ys[yi+1]-y if yi+1 < len(ys) else strip
                    result = np.full((count, src.width), np.nan, "float32")
                    np.divide(accum[:count], norm[:count], out=result, where=norm[:count] > 0)
                    dst.write(result, 1, window=Window(0, y, src.width, count))
                    if count < strip:
                        accum[:strip-count] = accum[count:]
                        norm[:strip-count] = norm[count:]
                        accum[strip-count:] = 0
                        norm[strip-count:] = 0
                    else:
                        accum.fill(0)
                        norm.fill(0)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output
