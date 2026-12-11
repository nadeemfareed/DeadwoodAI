"""Versioned post-processing defaults for DeadwoodAI."""
from __future__ import annotations

from copy import deepcopy

DEFAULT_POST_PROFILE = "deadwoodai-post-v1"
POST_PROFILES = {
    DEFAULT_POST_PROFILE: {
        "rect_fill_min": 0.92,
        "box_max_elong": 1.6,
        "box_min_area": 10.0,
        "max_area": 500.0,
        "max_wid": 8.0,
        "max_len": 50.0,
        "min_area": 0.5,
        "min_len": 1.0,
        "log_max_wid": 2.5,
        "min_lw": 6.0,
        "min_elong": 6.0,
        "max_compact": 0.30,
        "overlap_ratio": 0.70,
    },
    # Keep the stricter legacy profile for SAM pseudo-label selection, but use
    # a recall-oriented candidate screen for CNN outputs. Shape heuristics are
    # not allowed to reject candidates solely for low elongation or compactness.
    "deadwoodai-cnn-conservative-v1": {
        "rect_fill_min": 0.92,
        "box_max_elong": 1.6,
        "box_min_area": 10.0,
        "max_area": 500.0,
        "max_wid": 8.0,
        "max_len": 50.0,
        "min_area": 0.02,
        "min_len": 0.25,
        "log_max_wid": 8.0,
        "min_lw": 1.0,
        "min_elong": 1.0,
        "max_compact": 1.0,
        "overlap_ratio": 0.70,
    },
}

def get_post_profile(name: str = DEFAULT_POST_PROFILE) -> dict:
    try:
        return deepcopy(POST_PROFILES[name])
    except KeyError as exc:
        raise ValueError(f"Unknown post profile '{name}'. Available profiles: {list(POST_PROFILES)}") from exc
