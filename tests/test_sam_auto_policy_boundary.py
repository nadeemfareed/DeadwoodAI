from deadwoodai.sam.execution import resolve_sam_execution_policy


GIB = 1024 ** 3


def test_auto_8gb_gpu_selects_32():
    policy = resolve_sam_execution_policy(
        requested_device="auto",
        cuda_available=True,
        total_vram_bytes=8 * GIB,
        gpu_name="Ada Laptop GPU",
        explicit_points_per_batch=None,
    )

    assert policy.device == "cuda"
    assert policy.points_per_batch == 32
    assert policy.policy_name == "cuda-8gb"


def test_auto_32gb_gpu_selects_64():
    policy = resolve_sam_execution_policy(
        requested_device="auto",
        cuda_available=True,
        total_vram_bytes=32 * GIB,
        gpu_name="NVIDIA RTX 5000 Ada Generation",
        explicit_points_per_batch=None,
    )

    assert policy.device == "cuda"
    assert policy.points_per_batch == 64
    assert policy.policy_name == "cuda-workstation"


def test_explicit_value_still_wins():
    policy = resolve_sam_execution_policy(
        requested_device="auto",
        cuda_available=True,
        total_vram_bytes=8 * GIB,
        gpu_name="Ada Laptop GPU",
        explicit_points_per_batch=16,
    )

    assert policy.points_per_batch == 16
    assert policy.policy_name == "explicit"