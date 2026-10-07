import pytest

from deadwoodai.sam.execution import (
    recommended_points_per_batch,
    resolve_sam_execution_policy,
)


GIB = 1024 ** 3


@pytest.mark.parametrize(
    "vram_gib,expected",
    [
        (4.0, 16),
        (6.0, 16),
        (8.0, 32),
        (12.0, 48),
        (16.0, 64),
        (24.0, 64),
        (32.0, 64),
        (48.0, 64),
    ],
)
def test_recommended_points_per_batch(vram_gib, expected):
    assert recommended_points_per_batch(vram_gib) == expected


def test_8gb_laptop_policy():
    policy = resolve_sam_execution_policy(
        requested_device="auto",
        cuda_available=True,
        total_vram_bytes=8 * GIB,
        gpu_name="8 GB Ada Laptop GPU",
    )

    assert policy.device == "cuda"
    assert policy.points_per_batch == 32
    assert policy.policy_name == "cuda-8gb"


def test_32gb_workstation_policy():
    policy = resolve_sam_execution_policy(
        requested_device="auto",
        cuda_available=True,
        total_vram_bytes=32 * GIB,
        gpu_name="NVIDIA RTX 5000 Ada Generation",
    )

    assert policy.device == "cuda"
    assert policy.points_per_batch == 64
    assert policy.policy_name == "cuda-workstation"


def test_explicit_batch_overrides_auto_policy():
    policy = resolve_sam_execution_policy(
        requested_device="cuda",
        cuda_available=True,
        total_vram_bytes=8 * GIB,
        gpu_name="8 GB Ada Laptop GPU",
        explicit_points_per_batch=64,
    )

    assert policy.points_per_batch == 64
    assert policy.policy_name == "explicit"


def test_cpu_policy():
    policy = resolve_sam_execution_policy(
        requested_device="auto",
        cuda_available=False,
    )

    assert policy.device == "cpu"
    assert policy.points_per_batch == 16


def test_invalid_batch_rejected():
    with pytest.raises(ValueError):
        resolve_sam_execution_policy(
            requested_device="cuda",
            cuda_available=True,
            total_vram_bytes=8 * GIB,
            explicit_points_per_batch=0,
        )