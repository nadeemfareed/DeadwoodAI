param(
    [string]$Destination = "D:\DeadwoodAI_MIGRATION",
    [string]$EnvironmentName = "deadwoodai",
    [switch]$SkipEnvironmentPack
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Bundle = Join-Path $Destination "DeadwoodAI_$Stamp"
$RepoOut = Join-Path $Bundle "repo"
$ModelOut = Join-Path $Bundle "models"
$EnvOut = Join-Path $Bundle "environment"
$DiagOut = Join-Path $Bundle "diagnostics"
New-Item -ItemType Directory -Force -Path $RepoOut,$ModelOut,$EnvOut,$DiagOut | Out-Null

Write-Host "[1/9] Copying complete Git repository (including .git and uncommitted work)..."
robocopy $Repo $RepoOut /MIR /XD ".pytest_cache" "__pycache__" ".ruff_cache" ".mypy_cache" "dist" "build" /XF "*.pyc" | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed with code $LASTEXITCODE" }

Write-Host "[2/9] Recording Git state and patches..."
git -C $Repo status --short --branch | Out-File (Join-Path $DiagOut "git_status.txt") -Encoding utf8
git -C $Repo log -1 --decorate --oneline | Out-File (Join-Path $DiagOut "git_head.txt") -Encoding utf8
git -C $Repo branch -vv | Out-File (Join-Path $DiagOut "git_branches.txt") -Encoding utf8
git -C $Repo remote -v | Out-File (Join-Path $DiagOut "git_remotes.txt") -Encoding utf8
git -C $Repo diff --binary | Out-File (Join-Path $DiagOut "working_tree.patch") -Encoding utf8
git -C $Repo diff --cached --binary | Out-File (Join-Path $DiagOut "staged.patch") -Encoding utf8

Write-Host "[3/9] Exporting verified SAM ViT-H checkpoint..."
conda run -n $EnvironmentName python -m deadwoodai sam-model export --model vit_h --destination $ModelOut
if ($LASTEXITCODE -ne 0) { throw "SAM model export failed" }
conda run -n $EnvironmentName python -m deadwoodai sam-model verify --model vit_h | Out-File (Join-Path $DiagOut "model_verification.txt") -Encoding utf8

Write-Host "[4/9] Exporting environment specifications..."
conda env export -n $EnvironmentName --no-builds | Out-File (Join-Path $EnvOut "environment-export.yml") -Encoding utf8
conda list -n $EnvironmentName --explicit | Out-File (Join-Path $EnvOut "conda-explicit-win64.txt") -Encoding ascii
conda run -n $EnvironmentName python -m pip freeze | Out-File (Join-Path $EnvOut "pip-freeze.txt") -Encoding utf8
conda run -n $EnvironmentName python -m pip list --format=json | Out-File (Join-Path $EnvOut "pip-list.json") -Encoding utf8

Write-Host "[5/9] Packing the complete working environment for offline transfer..."
if (-not $SkipEnvironmentPack) {
    $CondaPack = Get-Command conda-pack -ErrorAction SilentlyContinue
    if (-not $CondaPack) {
        Write-Host "      conda-pack not found; installing it into base environment..."
        conda install -n base -c conda-forge conda-pack -y
        if ($LASTEXITCODE -ne 0) { throw "Unable to install conda-pack. Re-run with -SkipEnvironmentPack only if offline environment transfer is not required." }
    }
    conda-pack -n $EnvironmentName -o (Join-Path $EnvOut "deadwoodai-win64.tar.gz") --force
    if ($LASTEXITCODE -ne 0) { throw "conda-pack failed" }
} else {
    Write-Warning "Environment pack skipped. The target machine will need to download/recreate packages."
}

Write-Host "[6/9] Recording hardware/runtime diagnostics..."
conda run -n $EnvironmentName python -m deadwoodai doctor | Out-File (Join-Path $DiagOut "deadwoodai-doctor.txt") -Encoding utf8
try { nvidia-smi | Out-File (Join-Path $DiagOut "nvidia-smi.txt") -Encoding utf8 } catch { "nvidia-smi unavailable" | Out-File (Join-Path $DiagOut "nvidia-smi.txt") }

Write-Host "[7/9] Writing checksums for portable binary assets..."
Get-ChildItem $ModelOut -File | Get-FileHash -Algorithm SHA256 | Format-Table -AutoSize | Out-String | Out-File (Join-Path $DiagOut "model_sha256.txt") -Encoding utf8
$PackedEnv = Join-Path $EnvOut "deadwoodai-win64.tar.gz"
if (Test-Path $PackedEnv) {
    Get-FileHash $PackedEnv -Algorithm SHA256 | Format-Table -AutoSize | Out-String | Out-File (Join-Path $DiagOut "environment_pack_sha256.txt") -Encoding utf8
}

Write-Host "[8/9] Copying restore tools and documentation..."
Copy-Item (Join-Path $Repo "migration\RESTORE_ON_NEW_COMPUTER.md") (Join-Path $Bundle "RESTORE_ON_NEW_COMPUTER.md") -Force
Copy-Item (Join-Path $Repo "scripts\restore_migration.ps1") (Join-Path $Bundle "restore_migration.ps1") -Force

Write-Host "[9/9] Writing migration manifest..."
$ModelFile = Get-ChildItem $ModelOut -Filter "sam_vit_h_4b8939.pth" | Select-Object -First 1
$Manifest = @"
DeadwoodAI portable migration bundle
Created: $(Get-Date -Format "yyyy-MM-dd HH:mm:ss")
Source repo: $Repo
Environment: $EnvironmentName
Repository copied with .git: YES
SAM ViT-H checkpoint included: $([bool]$ModelFile)
Packed Windows environment included: $(Test-Path $PackedEnv)

TARGET REQUIREMENTS
- Windows x86-64
- Compatible NVIDIA GPU/driver for CUDA acceleration
- PowerShell
- Conda is recommended but NOT required when the packed environment is present

The NVIDIA driver and research datasets are intentionally not embedded.
"@
$Manifest | Out-File (Join-Path $Bundle "MIGRATION_MANIFEST.txt") -Encoding utf8

Write-Host ""
Write-Host "MIGRATION BUNDLE READY: $Bundle"
Write-Host "Copy this entire folder to the new computer or an external drive."
Write-Host "The packed environment and SAM checkpoint avoid heavy re-downloads."
