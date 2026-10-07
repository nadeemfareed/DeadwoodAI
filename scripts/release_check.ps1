param([switch]$Build)

$ErrorActionPreference = "Stop"

$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Repo

function Invoke-Native {
    param(
        [Parameter(Mandatory=$true)]
        [string]$Name,

        [Parameter(Mandatory=$true)]
        [scriptblock]$Command
    )

    Write-Host $Name

    & $Command

    if ($LASTEXITCODE -ne 0) {
        throw "$Name FAILED with exit code $LASTEXITCODE"
    }
}

Invoke-Native "[1/7] Git diff hygiene" {
    git diff --check
}

Invoke-Native "[2/7] Compile" {
    python -m compileall -q deadwoodai
}

Invoke-Native "[3/7] Tests" {
    python -m pytest -q
}

Write-Host "[4/7] CLI"

python -m deadwoodai --help | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "[4/7] CLI root help FAILED with exit code $LASTEXITCODE"
}

python -m deadwoodai predict --help | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "[4/7] predict help FAILED with exit code $LASTEXITCODE"
}

python -m deadwoodai doctor | Out-Host
if ($LASTEXITCODE -ne 0) {
    throw "[4/7] doctor FAILED with exit code $LASTEXITCODE"
}

Invoke-Native "[5/7] Model verification" {
    python -m deadwoodai sam-model verify --model vit_h
}

Invoke-Native "[6/7] Dependency consistency" {
    python -m pip check
}

if ($Build) {

    Write-Host "[7/7] Build distributions"

    python -m pip install -q build twine
    if ($LASTEXITCODE -ne 0) {
        throw "[7/7] Installing build tools FAILED with exit code $LASTEXITCODE"
    }

    Remove-Item ".\dist" -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item ".\build" -Recurse -Force -ErrorAction SilentlyContinue

    python -m build
    if ($LASTEXITCODE -ne 0) {
        throw "[7/7] Package build FAILED with exit code $LASTEXITCODE"
    }

    python -m twine check ".\dist\*"
    if ($LASTEXITCODE -ne 0) {
        throw "[7/7] Twine validation FAILED with exit code $LASTEXITCODE"
    }

} else {

    Write-Host "[7/7] Build skipped (use -Build for release artifact check)"
}

Write-Host ""
Write-Host "========================================"
Write-Host " DEADWOODAI RELEASE CHECKS PASSED"
Write-Host "========================================"
