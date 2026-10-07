"""Versioned scientific SAM profiles for DeadwoodAI."""

from __future__ import annotations

from copy import deepcopy

DEFAULT_SAM_PROFILE = "deadwoodai-sam1-v1"

SAM_PROFILES = {
    "deadwoodai-sam1-v1": {
        "model_type": "vit_h",
        "device": "auto",
        "use_tiles": True,
        "tile_size": 1024,
        "overlap": 256,
        "points_per_side": 32,
        "points_per_batch": 64,
        "pred_iou_thresh": 0.65,
        "stability_score_thresh": 0.75,
        "box_nms_thresh": 0.90,
        "min_mask_region_area": 40,
        "min_poly_area_map": 0.0,
        "max_poly_area_map": 1.0e12,
        "simplify_tolerance": 0.0,
        "preprocess": {
            "enable": True,
            "clip_percentiles": [1.0, 99.0],
            "gamma": 1.2,
            "per_channel": True,
            "clahe": {
                "enable": True,
                "clip_limit": 2.0,
                "tile_grid_size": 8,
            },
            "unsharp": {
                "enable": False,
                "amount": 0.5,
                "radius": 1.5,
            },
        },
    },
}


def get_sam_profile(name: str = DEFAULT_SAM_PROFILE) -> dict:
    """Return an independent copy of a versioned DeadwoodAI SAM profile."""
    try:
        return deepcopy(SAM_PROFILES[name])
    except KeyError as exc:
        raise ValueError(
            f"Unknown SAM profile '{name}'. "
            f"Available profiles: {list(SAM_PROFILES)}"
        ) from exc
