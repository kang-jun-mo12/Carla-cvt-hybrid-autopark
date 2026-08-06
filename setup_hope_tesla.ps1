[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$Hope = Join-Path $Repo "third_party\HOPE"
$HopeSource = Join-Path $Hope "src\configs.py"
$Patch = Join-Path $Repo "patches\hope_tesla_model3.patch"

if (-not (Test-Path -LiteralPath $Patch)) {
    throw "HOPE Tesla patch not found: $Patch"
}

if (-not (Test-Path -LiteralPath $HopeSource)) {
    & git -C $Repo submodule update --init --recursive -- third_party/HOPE
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to initialize the upstream HOPE submodule."
    }
}

& git -C $Hope apply --reverse --check $Patch 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "HOPE Tesla/CARLA patch is already applied." -ForegroundColor Green
    exit 0
}

& git -C $Hope apply --check $Patch
if ($LASTEXITCODE -ne 0) {
    throw "HOPE patch does not apply cleanly. Reset only the submodule changes or inspect the local diff."
}

& git -C $Hope apply $Patch
if ($LASTEXITCODE -ne 0) {
    throw "Failed to apply the HOPE Tesla/CARLA patch."
}

Write-Host "Applied HOPE Tesla/CARLA training and live-inference adaptations." -ForegroundColor Green
