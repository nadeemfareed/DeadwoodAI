"""
Hardware-aware execution policy for DeadwoodAI.

This module controls computational execution only. It must not alter
scientific SAM profile parameters such as points_per_side, thresholds,
tile size, overlap, or preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


GIB = 1024 ** 3


@dataclass(frozen=True)
class SamExecutionPolicy:
    device: str
    points_per_batch: int
    gpu_name: Optional[str]
    total_vram_gib: float
    policy_name: str
    reason: str


def recommended_points_per_batch(total_vram_gib: float) -> int:
    """
    Conservative SAM ViT-H prompt batching.

    The current DeadwoodAI reference benchmark established 64 as the
    preferred workstation value. Smaller GPUs use a conservative value
    to retain memory headroom.

    This changes execution batching only; it does not change the SAM
    prompt grid or scientific segmentation profile.
    """
    vram = float(total_vram_gib)

    if vram < 0:
        raise ValueError("total_vram_gib must be >= 0")

    if vram < 7.0:
        return 16

    if vram < 10.0:
        return 32

    if vram < 16.0:
        return 48

    return 64


def resolve_sam_execution_policy(
    *,
    requested_device: str,
    cuda_available: bool,
    total_vram_bytes: int = 0,
    gpu_name: Optional[str] = None,
    explicit_points_per_batch: Optional[int] = None,
) -> SamExecutionPolicy:
    """
    Resolve DeadwoodAI execution settings from available hardware.

    Explicit points_per_batch always wins. This preserves exact
    reproducibility for benchmark/research runs.
    """
    requested = str(requested_device or "auto").strip().lower()

    if requested in ("auto", "cuda_if_available", "gpu"):
        device = "cuda" if cuda_available else "cpu"
    elif requested == "cuda":
        device = "cuda" if cuda_available else "cpu"
    elif requested == "cpu":
        device = "cpu"
    else:
        raise ValueError(
            f"Unsupported device '{requested_device}'. "
            "Use cpu, cuda, or auto."
        )

    if explicit_points_per_batch is not None:
        batch = int(explicit_points_per_batch)

        if batch < 1:
            raise ValueError("points_per_batch must be >= 1")

        return SamExecutionPolicy(
            device=device,
            points_per_batch=batch,
            gpu_name=gpu_name if device == "cuda" else None,
            total_vram_gib=(
                float(total_vram_bytes) / GIB
                if device == "cuda"
                else 0.0
            ),
            policy_name="explicit",
            reason="points_per_batch explicitly supplied",
        )

    if device == "cpu":
        return SamExecutionPolicy(
            device="cpu",
            points_per_batch=16,
            gpu_name=None,
            total_vram_gib=0.0,
            policy_name="cpu-safe",
            reason="CUDA unavailable or CPU explicitly requested",
        )

    total_vram_gib = float(total_vram_bytes) / GIB

    batch = recommended_points_per_batch(total_vram_gib)

    if total_vram_gib < 7.0:
        name = "cuda-low-vram"
    elif total_vram_gib < 10.0:
        name = "cuda-8gb"
    elif total_vram_gib < 16.0:
        name = "cuda-mid-vram"
    else:
        name = "cuda-workstation"

    return SamExecutionPolicy(
        device="cuda",
        points_per_batch=batch,
        gpu_name=gpu_name,
        total_vram_gib=total_vram_gib,
        policy_name=name,
        reason=(
            f"automatic SAM execution policy for "
            f"{total_vram_gib:.1f} GiB VRAM"
        ),
    )