# DeadwoodAI workstation migration

The migration bundle is designed so a second Windows x86-64 workstation can run DeadwoodAI without downloading the multi-gigabyte SAM checkpoint or rebuilding the Python/geospatial/PyTorch environment from the internet.

## What the bundle carries

- complete repository, including `.git` history and current working tree;
- verified SAM ViT-H checkpoint;
- packed `deadwoodai` Windows environment (`deadwoodai-win64.tar.gz`) when `conda-pack` is available;
- Conda YAML, explicit Conda package list, pip freeze and pip package inventory as fallback/reproducibility records;
- Git state and binary patches for uncommitted/staged changes;
- DeadwoodAI doctor output, NVIDIA diagnostics and SHA-256 checksums;
- restore script.

## What it cannot carry

The NVIDIA Windows driver belongs to the target operating system. Install a compatible NVIDIA driver on the new workstation. Research imagery/results are not automatically included and must be copied separately.

## Source workstation

From the authoritative repository:

```powershell
conda activate deadwoodai
cd "C:\Users\fareed.nadeem\git\DeadwoodAI"
powershell -ExecutionPolicy Bypass -File ".\scripts\export_migration.ps1" -Destination "D:\DeadwoodAI_MIGRATION"
```

Do not use `-SkipEnvironmentPack` for the final migration. The packed environment is what avoids large dependency downloads on the destination machine.

## Destination workstation

Copy the entire generated `DeadwoodAI_YYYYMMDD_HHMMSS` directory to the new machine, open PowerShell in it, and run:

```powershell
powershell -ExecutionPolicy Bypass -File ".\restore_migration.ps1"
```

The restore process prefers the packed offline environment, rebinds the editable install to the restored repository, copies the SAM checkpoint into the new user's managed model cache, verifies its checksum, runs `deadwoodai doctor`, and explicitly checks CUDA.

## Acceptance gate

Before production imagery, confirm:

```text
SAM checkpoint: verified
SAM import: PASS
CUDA: True
GPU: <expected NVIDIA GPU>
```

A successful repository/environment restore with `CUDA: False` is not a GPU-ready production installation; fix the NVIDIA driver before running large imagery.
