"""CNN proposal boxes followed by native, prompt-conditioned SAM segmentation.

CNN probabilities locate candidates; they are never used as the final boundary
or an immutable foreground mask. Completed tiles are persisted for CPU resume.
SAM quality scores are model estimates, not measured detection accuracy.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import geopandas as gpd
import cv2
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.windows import Window
from scipy import ndimage as ndi
from shapely.geometry import box, mapping, shape


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def select_mask(logits, scores, proposal, *, quality_min=.65, stability_min=.75,
                minimum_pixels=5, min_support=.3, max_area_factor=3.0,
                pixel_size=None, min_elongation=0., max_width_m=None):
    """Choose a stable, quality-ranked mask supported by the candidate region."""
    options = []
    for index, (values, score) in enumerate(zip(logits, scores)):
        mask = values > 0
        size = int(mask.sum())
        stable_union = int((values > -1).sum())
        stability = float((values > 1).sum()/max(stable_union, 1))
        support = float((mask & proposal).sum()/max(size, 1))
        if (not np.isfinite(score) or score < quality_min or stability < stability_min or
                size < minimum_pixels or size > max_area_factor*proposal.sum() or support < min_support):
            continue
        if min_elongation > 0:
            linked, _ = ndi.label(mask, structure=np.ones((3,3)))
            overlaps = np.bincount(linked[proposal].ravel(), minlength=int(linked.max())+1)
            overlaps[0] = 0
            if not overlaps.any():
                continue
            main = linked == int(overlaps.argmax())
            points = cv2.findNonZero(main.astype("uint8"))
            if points is None:
                continue
            width, height = cv2.minAreaRect(points)[1]
            length, width = max(width, height)+1., min(width, height)+1.
            if length/width < min_elongation or (max_width_m is not None and width*pixel_size > max_width_m):
                continue
        options.append((float(score), stability, index, support))
    if not options:
        return None
    score, stability, index, support = max(options)
    return index, dict(sam_score=score, stability=stability, cnn_support=support)


def foreground_point(proposal, probability):
    """Choose a single interior anchor, weighted by CNN probability."""
    distance = cv2.distanceTransform(proposal.astype("uint8"), cv2.DIST_L2, 3)
    weighted = distance*np.where(proposal & np.isfinite(probability), probability, 0.)
    row, col = np.unravel_index(weighted.argmax(), proposal.shape)
    if not proposal[row, col]:
        raise ValueError("Foreground anchor requires a nonempty proposal")
    return int(col), int(row)


def proposal_windows(labels, sizes, pixel_size, *, tile_size, overlap, min_pixels,
                     min_length_m, margin):
    """Assign each proposal once, to a containing tile with maximal edge margin."""
    height, width = labels.shape
    stride = tile_size-overlap
    if stride <= 0:
        raise ValueError("tile_size must exceed overlap")
    windows = [(col, row, min(tile_size, width-col), min(tile_size, height-row))
               for row in range(0, max(height-overlap, 1), stride)
               for col in range(0, max(width-overlap, 1), stride)]
    groups = {window: [] for window in windows}
    audits = []
    regions = ndi.find_objects(labels)
    for index in range(1, len(sizes)):
        if sizes[index] < min_pixels:
            continue
        region = regions[index-1]
        r0, r1, c0, c1 = region[0].start, region[0].stop, region[1].start, region[1].stop
        item = dict(proposal_id=index, input_pixels=int(sizes[index]),
                    col0=max(0, c0-margin), row0=max(0, r0-margin),
                    col1=min(width, c1+margin), row1=min(height, r1+margin))
        if math.hypot(r1-r0, c1-c0)*pixel_size < min_length_m:
            audits.append({**item, "status": "unresolved:short_proposal"})
            continue
        if item["col1"]-item["col0"] > tile_size or item["row1"]-item["row0"] > tile_size:
            audits.append({**item, "status": "unresolved:proposal_exceeds_tile"})
            continue
        choices = []
        for window in groups:
            col, row, w, h = window
            edge = min(item["col0"]-col, item["row0"]-row,
                       col+w-item["col1"], row+h-item["row1"])
            if edge >= 0:
                choices.append((edge, window))
        if choices:
            selected = max(choices)[1]
        else:
            col = min(max(0, (item["col0"]+item["col1"]-tile_size)//2), max(0, width-tile_size))
            row = min(max(0, (item["row0"]+item["row1"]-tile_size)//2), max(0, height-tile_size))
            selected = (col, row, min(tile_size, width-col), min(tile_size, height-row))
            groups.setdefault(selected, [])
        groups[selected].append(item)
    return [(window, items) for window, items in groups.items() if items], audits


def prompt_sam(image_path, probability_path, checkpoint, output, *, device="cpu",
               model_type="vit_h", threshold=.5, min_area_m2=.1, min_length_m=1.,
               tile_size=1024, overlap=256, box_margin=4, batch_size=4, resume=False):
    if (device not in ("cpu", "cuda") or not 0 < threshold < 1 or
            not math.isfinite(min_area_m2) or min_area_m2 <= 0 or
            not math.isfinite(min_length_m) or min_length_m < 0 or
            tile_size < 32 or not 0 <= overlap < tile_size or
            box_margin < 0 or batch_size < 1):
        raise ValueError("Invalid CNN-to-SAM refinement settings")
    import torch
    from segment_anything import SamPredictor, sam_model_registry
    from deadwoodai.sam.profiles import get_sam_profile
    from deadwoodai.sam.utils_geo import robust_uint8_rgb, preprocess_rgb_uint8
    from .labels import rgb_bands

    defaults = get_sam_profile()
    output = Path(output).resolve()
    if output.exists() and not resume:
        raise FileExistsError(f"Choose a new output directory: {output}")
    config = dict(method="cnn_box_point_prompted_sam_v2", model_type=model_type, threshold=threshold,
                  min_area_m2=min_area_m2, min_length_m=min_length_m, tile_size=tile_size,
                  overlap=overlap, box_margin=box_margin, batch_size=batch_size,
                  quality_min=defaults["pred_iou_thresh"], stability_min=defaults["stability_score_thresh"],
                  min_cnn_support=.3, max_mask_area_factor=3.,
                  mask_selection_min_elongation=6., mask_selection_max_width_m=2.5,
                  foreground_prompt="probability_weighted_interior_point",
                  preprocess=defaults["preprocess"], image_sha256=digest(image_path),
                  probability_sha256=digest(probability_path), checkpoint_sha256=digest(checkpoint))
    if resume:
        previous = json.loads((output / "run_manifest.json").read_text())
        if previous["configuration"] != config:
            raise ValueError("Resume inputs, checkpoint or scientific settings differ")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "tiles").mkdir()
        (output / "embeddings").mkdir()
        (output / "run_manifest.json").write_text(json.dumps(dict(status="running", device=device,
                                                               configuration=config), indent=2))

    with rasterio.open(image_path) as src, rasterio.open(probability_path) as probability:
        bands = rgb_bands(src)
        if probability.count != 1 or (src.shape, src.crs, src.transform) != (probability.shape, probability.crs, probability.transform):
            raise ValueError("RGB and CNN probability grids must match exactly")
        if (src.crs is None or not src.crs.is_projected or
                not math.isclose(src.crs.linear_units_factor[1], 1.) or src.transform.b or src.transform.d):
            raise ValueError("CNN-to-SAM refinement requires an unrotated projected metre grid")
        values = probability.read(1)
        valid = np.isfinite(values) & (probability.read_masks(1) > 0) & np.all(src.read_masks(bands) > 0, axis=0)
        if np.any(valid & ((values < 0) | (values > 1))):
            raise ValueError("CNN probabilities must lie in [0,1]")
        labels, count = ndi.label(valid & (values >= threshold), structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())
        pixel_area = abs(src.transform.a*src.transform.e)
        min_pixels = max(5, math.ceil(min_area_m2/pixel_area))
        groups, audits = proposal_windows(labels, sizes, abs(src.transform.a),
            tile_size=tile_size, overlap=overlap, min_pixels=min_pixels,
            min_length_m=min_length_m, margin=box_margin)
        print(f"CNN-to-SAM: {sum(len(items) for _, items in groups)} proposals in {len(groups)} tiles; "
              f"{len(audits)} unresolved before SAM", flush=True)
        if device == "cpu":
            torch.set_num_threads(8)
        model = sam_model_registry[model_type](checkpoint=str(checkpoint)).to(device).eval()
        predictor = SamPredictor(model)
        records = []
        with torch.inference_mode():
            for tile_index, (bounds, items) in enumerate(groups):
                saved = output / "tiles" / f"tile_{tile_index:03d}.json"
                if saved.exists():
                    completed = json.loads(saved.read_text())
                    records.extend({**record, "geometry": shape(record["geometry"])} for record in completed["records"])
                    audits.extend(completed["audit"])
                    print(f"Tile {tile_index+1}/{len(groups)} resumed", flush=True)
                    continue
                col, row, width, height = bounds
                window = Window(*bounds)
                data = src.read(bands, window=window).transpose(1, 2, 0)
                rgb = preprocess_rgb_uint8(robust_uint8_rgb(data), defaults["preprocess"])
                print(f"Tile {tile_index+1}/{len(groups)}: encoding RGB; {len(items)} proposals", flush=True)
                embedding_path = output / "embeddings" / f"tile_{tile_index:03d}.pt"
                if embedding_path.exists():
                    cached = torch.load(embedding_path, map_location=device, weights_only=True)
                    if tuple(cached["bounds"]) != bounds:
                        raise ValueError("Cached embedding tile differs")
                    predictor.reset_image()
                    predictor.features = cached["features"]
                    predictor.original_size = tuple(cached["original_size"])
                    predictor.input_size = tuple(cached["input_size"])
                    predictor.is_image_set = True
                else:
                    predictor.set_image(rgb)
                    embedding_temporary = embedding_path.with_suffix(".partial.pt")
                    torch.save(dict(features=predictor.get_image_embedding().cpu(), bounds=bounds,
                                    original_size=predictor.original_size, input_size=predictor.input_size),
                               embedding_temporary)
                    embedding_temporary.replace(embedding_path)
                tile_records, tile_audit = [], []
                local_ids = labels[row:row+height, col:col+width]
                local_valid = valid[row:row+height, col:col+width]
                for start in range(0, len(items), batch_size):
                    batch = items[start:start+batch_size]
                    boxes = np.asarray([[item["col0"]-col, item["row0"]-row,
                                         item["col1"]-col, item["row1"]-row] for item in batch], dtype="float32")
                    boxes = predictor.transform.apply_boxes_torch(torch.as_tensor(boxes, device=device), (height, width))
                    points = []
                    for item in batch:
                        c0, c1, r0, r1 = item["col0"], item["col1"], item["row0"], item["row1"]
                        point_col, point_row = foreground_point(labels[r0:r1, c0:c1] == item["proposal_id"], values[r0:r1, c0:c1])
                        item["point_col"], item["point_row"] = c0+point_col, r0+point_row
                        points.append([[c0+point_col-col, r0+point_row-row]])
                    points = predictor.transform.apply_coords_torch(torch.as_tensor(points, dtype=torch.float32, device=device), (height,width))
                    point_labels = torch.ones((len(batch),1), dtype=torch.int64, device=device)
                    logits, qualities, _ = predictor.predict_torch(points, point_labels, boxes=boxes,
                                                                  multimask_output=True, return_logits=True)
                    logits = logits.cpu().numpy()
                    qualities = qualities.cpu().numpy()
                    for item, choices, scores in zip(batch, logits, qualities):
                        proposal = local_ids == item["proposal_id"]
                        selected = select_mask(choices, scores, proposal,
                            quality_min=config["quality_min"], stability_min=config["stability_min"],
                            minimum_pixels=min_pixels, min_support=config["min_cnn_support"],
                            max_area_factor=config["max_mask_area_factor"], pixel_size=abs(src.transform.a),
                            min_elongation=config["mask_selection_min_elongation"],
                            max_width_m=config["mask_selection_max_width_m"])
                        if selected is None:
                            tile_audit.append({**item, "status": "unresolved:no_supported_stable_sam_mask"})
                            continue
                        selected_index, metrics = selected
                        mask = (choices[selected_index] > 0) & local_valid
                        # Keep connected regions linked to the original candidate.
                        components, _ = ndi.label(mask, structure=np.ones((3, 3)))
                        overlaps = np.bincount(components[proposal].ravel(), minlength=int(components.max())+1)
                        overlaps[0] = 0
                        mask = components == int(overlaps.argmax()) if overlaps.any() else np.zeros_like(mask)
                        accepted = 0
                        for geometry, _ in shapes(mask.astype("uint8"), mask=mask,
                                transform=src.window_transform(window), connectivity=8):
                            polygon = shape(geometry)
                            if not polygon.is_valid:
                                polygon = polygon.buffer(0)
                            if polygon.is_empty or polygon.area < min_area_m2:
                                continue
                            tile_records.append(dict(proposal_id=item["proposal_id"], tile_id=tile_index,
                                                     **metrics, geometry=polygon))
                            accepted += 1
                        tile_audit.append({**item, **metrics,
                                           "status": "sam_candidate" if accepted else "unresolved:small_or_empty"})
                    if start and start % (batch_size*25) == 0:
                        print(f"Tile {tile_index+1}: {min(start+batch_size,len(items))}/{len(items)} prompts", flush=True)
                persisted = dict(records=[{**record, "geometry": mapping(record["geometry"])} for record in tile_records],
                                 audit=tile_audit)
                temporary = saved.with_suffix(".partial.json")
                temporary.write_text(json.dumps(persisted))
                temporary.replace(saved)
                records.extend(tile_records)
                audits.extend(tile_audit)
                print(f"Tile {tile_index+1}/{len(groups)} complete: {len(tile_records)} mask parts", flush=True)
        frame = gpd.GeoDataFrame(records, columns=["proposal_id", "tile_id", "sam_score", "stability", "cnn_support", "geometry"], crs=src.crs)
        if len(frame):
            frame.to_file(output / "sam_prompted_raw.gpkg", layer="sam_prompted", driver="GPKG")
        columns = ["proposal_id", "input_pixels", "col0", "row0", "col1", "row1", "point_col", "point_row", "status", "sam_score", "stability", "cnn_support"]
        with (output / "prompt_audit.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(audits)
        proposal_rows = []
        for item in audits:
            x0, y0 = src.transform * (item["col0"], item["row0"])
            x1, y1 = src.transform * (item["col1"], item["row1"])
            proposal_rows.append(dict(proposal_id=item["proposal_id"], status=item["status"],
                                      geometry=box(x0, y1, x1, y0)))
        if proposal_rows:
            gpd.GeoDataFrame(proposal_rows, crs=src.crs).to_file(output / "cnn_prompt_boxes.gpkg", driver="GPKG")
        summary = dict(status="complete", device=device, cpu_threads=8 if device == "cpu" else None,
                       configuration=config, image=str(Path(image_path).resolve()),
                       probability=str(Path(probability_path).resolve()), tiles=len(groups),
                       eligible_cnn_proposals=len(audits), prompted_proposals=sum(len(items) for _, items in groups),
                       proposals_with_sam_output=sum(item["status"] == "sam_candidate" for item in audits),
                       sam_mask_parts=len(frame), interpretation="Model candidates; SAM scores are not measured accuracy.")
        (output / "run_manifest.json").write_text(json.dumps(summary, indent=2))
    return output / "run_manifest.json"
