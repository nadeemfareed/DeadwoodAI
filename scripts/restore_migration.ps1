param(
    [string]$BundleRoot = $PSScriptRoot,
    [string]$InstallRoot = "$HOME\git\DeadwoodAI",
    [string]$EnvironmentName = "deadwoodai",
    [string]$PortableEnvRoot = "$HOME\deadwoodai-env"
)
$ErrorActionPreference = "Stop"
$RepoSource = Join-Path $BundleRoot "repo"
$Model = Get-ChildItem (Join-Path $BundleRoot "models") -Filter "sam_vit_h_4b8939.pth" | Select-Object -First 1
$PackedEnv = Join-Path $BundleRoot "environment\deadwoodai-win64.tar.gz"
$EnvYaml = Join-Path $BundleRoot "environment\environment-export.yml"
if (-not (Test-Path $RepoSource)) { throw "Repository missing from migration bundle: $RepoSource" }
if (-not $Model) { throw "SAM ViT-H checkpoint missing from migration bundle." }

Write-Host "[1/7] Restoring repository..."
New-Item -ItemType Directory -Force -Path (Split-Path $InstallRoot -Parent) | Out-Null
robocopy $RepoSource $InstallRoot /MIR | Out-Null
if ($LASTEXITCODE -ge 8) { throw "Repository restore failed with code $LASTEXITCODE" }

$Python = $null
if (Test-Path $PackedEnv) {
    Write-Host "[2/7] Restoring packed environment OFFLINE..."
    if (Test-Path $PortableEnvRoot) { Remove-Item $PortableEnvRoot -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $PortableEnvRoot | Out-Null
    tar -xzf $PackedEnv -C $PortableEnvRoot
    $Python = Join-Path $PortableEnvRoot "python.exe"
    if (-not (Test-Path $Python)) { throw "Packed environment extraction did not produce python.exe" }
    $CondaUnpack = Join-Path $PortableEnvRoot "Scripts\conda-unpack.exe"
    if (Test-Path $CondaUnpack) { & $CondaUnpack }
} else {
    Write-Host "[2/7] Packed environment unavailable; recreating with Conda (downloads may be required)..."
    if (-not (Get-Command conda -ErrorAction SilentlyContinue)) { throw "Conda is required because no packed environment was included." }
    conda env remove -n $EnvironmentName -y 2>$null
    conda env create -n $EnvironmentName -f $EnvYaml
    if ($LASTEXITCODE -ne 0) { throw "Conda environment creation failed." }
    $Prefix = (conda run -n $EnvironmentName python -c "import sys; print(sys.prefix)").Trim()
    $Python = Join-Path $Prefix "python.exe"
}

Write-Host "[3/7] Rebinding editable DeadwoodAI installation to restored repository..."
& $Python -m pip install -e $InstallRoot --no-deps
if ($LASTEXITCODE -ne 0) { throw "Editable install failed." }

Write-Host "[4/7] Restoring SAM checkpoint without downloading..."
$ModelDir = Join-Path $env:LOCALAPPDATA "DeadwoodAI\models"
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
$ModelTarget = Join-Path $ModelDir "sam_vit_h_4b8939.pth"
Copy-Item $Model.FullName $ModelTarget -Force

Write-Host "[5/7] Verifying SAM checkpoint..."
& $Python -m deadwoodai sam-model verify --model vit_h
if ($LASTEXITCODE -ne 0) { throw "SAM model verification failed." }

Write-Host "[6/7] Running runtime/GPU self-test..."
& $Python -m deadwoodai doctor
if ($LASTEXITCODE -ne 0) { throw "DeadwoodAI doctor failed." }

Write-Host "[7/7] Checking CUDA explicitly..."
& $Python -c "import torch,sys; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); sys.exit(0 if torch.cuda.is_available() else 2)"
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Restore succeeded, but CUDA is not available. Install/update the NVIDIA driver before production processing."
}

Write-Host ""
Write-Host "RESTORE COMPLETE"
Write-Host "Repo: $InstallRoot"
Write-Host "Python: $Python"
Write-Host "Model: $ModelTarget"
Write-Host ""
Write-Host "For the packed environment in a new PowerShell session:"
Write-Host "  & '$PortableEnvRoot\Scripts\activate.ps1'"
Write-Host "or invoke DeadwoodAI directly with:"
Write-Host "  & '$Python' -m deadwoodai doctor"
