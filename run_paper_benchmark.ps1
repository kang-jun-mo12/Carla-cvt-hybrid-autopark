[CmdletBinding()]
param(
    [string] $Checkpoint = "",
    [ValidateSet("core", "ood")]
    [string] $WeatherSet = "core",
    [ValidateRange(1, 100)]
    [int] $Repeats = 1,
    [string] $EpisodeIds = "",
    [ValidateRange(100, 300000)]
    [double] $HybridPathTimeMs = 30000,
    [switch] $StartCarla,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs
)

$ErrorActionPreference = "Stop"

$Repo = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$Parent = Split-Path -Parent $Repo
$CheckpointRelative = "checkpoints\caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719\best.pt"

if (-not $Checkpoint) {
    $checkpointCandidates = @(
        (Join-Path $Repo $CheckpointRelative),
        (Join-Path $Parent $CheckpointRelative)
    )
    $Checkpoint = $checkpointCandidates |
        Where-Object { Test-Path -LiteralPath $_ } |
        Select-Object -First 1
}
if (-not $Checkpoint -or -not (Test-Path -LiteralPath $Checkpoint)) {
    throw "Model 5 checkpoint not found. Pass -Checkpoint <best.pt>."
}
$Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path

$carlaRootCandidates = @(
    $env:CARLA_ROOT,
    $Repo,
    $Parent
) | Where-Object { $_ }
$CarlaRoot = $carlaRootCandidates |
    Where-Object {
        Test-Path -LiteralPath (Join-Path $_ "WindowsNoEditor\PythonAPI\carla")
    } |
    Select-Object -First 1
if (-not $CarlaRoot) {
    throw "CARLA 0.9.15 was not found. Set CARLA_ROOT."
}
$env:CARLA_ROOT = $CarlaRoot

$pythonCandidates = @(
    $env:CARLA_PYTHON_EXE,
    (Join-Path $Repo ".python370\python.exe"),
    (Join-Path $Repo ".venv370\Scripts\python.exe"),
    (Join-Path $Parent ".python370\python.exe"),
    (Join-Path $Parent ".venv370\Scripts\python.exe")
) | Where-Object { $_ }
$CarlaPython = $pythonCandidates |
    Where-Object { Test-Path -LiteralPath $_ } |
    Select-Object -First 1
if (-not $CarlaPython) {
    throw "CARLA Python 3.7 was not found. Set CARLA_PYTHON_EXE."
}
$env:CARLA_PYTHON_EXE = $CarlaPython

$workerCandidates = @(
    $env:CVT_WORKER_PYTHON,
    (Join-Path $Repo ".venv-train311\Scripts\python.exe"),
    (Join-Path $Parent ".venv-train311\Scripts\python.exe")
) | Where-Object { $_ }
$WorkerPython = $workerCandidates |
    Where-Object { Test-Path -LiteralPath $_ } |
    Select-Object -First 1
if (-not $WorkerPython) {
    throw "CVT worker Python was not found. Set CVT_WORKER_PYTHON."
}

if ($StartCarla) {
    $serverCandidates = @(
        (Join-Path $Repo "run_carla_server.ps1"),
        (Join-Path $Parent "run_carla_server.ps1")
    )
    $ServerLauncher = $serverCandidates |
        Where-Object { Test-Path -LiteralPath $_ } |
        Select-Object -First 1
    if (-not $ServerLauncher) {
        throw "run_carla_server.ps1 was not found."
    }
    & powershell.exe -ExecutionPolicy Bypass -File $ServerLauncher
    Start-Sleep -Seconds 8
}

$Runner = Join-Path $Repo "run_carla_python370.ps1"
$Benchmark = Join-Path $Repo "scripts\evaluate_caa_grid_cvt_parking_benchmark.py"
$arguments = @(
    $Benchmark,
    "--checkpoint", $Checkpoint,
    "--worker-mode", "windows",
    "--windows-worker-python", $WorkerPython,
    "--weather-set", $WeatherSet,
    "--repeats", [string]$Repeats,
    "--hybrid-path-time-ms",
    $HybridPathTimeMs.ToString(
        [System.Globalization.CultureInfo]::InvariantCulture
    )
)
if ($EpisodeIds) {
    $arguments += @("--episode-ids", $EpisodeIds)
}
if ($ExtraArgs) {
    $arguments += $ExtraArgs
}

$taskCount = if ($EpisodeIds) {
    @($EpisodeIds -split "," | Where-Object { $_.Trim() }).Count
}
elseif ($WeatherSet -eq "core") {
    96 * $Repeats
}
else {
    288 * $Repeats
}
Write-Host "Paper-style CARLA parking benchmark"
Write-Host "  checkpoint : $Checkpoint"
Write-Host "  protocol   : 16 slots x 6 poses x $Repeats repeat(s)"
Write-Host "  weather    : $WeatherSet"
Write-Host "  tasks      : $taskCount"
Write-Host ""

Set-Location -LiteralPath $Repo
& powershell.exe -ExecutionPolicy Bypass -File $Runner @arguments
exit $LASTEXITCODE
