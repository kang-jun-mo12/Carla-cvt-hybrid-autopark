[CmdletBinding()]
param(
    [string] $Checkpoint = "",
    [ValidateSet("core", "ood")]
    [string] $WeatherSet = "core",
    [ValidateRange(1, 100)]
    [int] $Repeats = 1,
    [ValidateSet("seeded", "collection-fixed")]
    [string] $SceneMode = "seeded",
    [string] $TestSlotIds = "",
    [string] $EpisodeIds = "",
    [ValidateRange(100, 300000)]
    [double] $HybridPathTimeMs = 30000,
    [ValidateSet("hybrid_astar", "hjba_star", "li_iterative_ocp", "la3t_star", "rl_ogm")]
    [string] $ParkingPlanner = "hybrid_astar",
    [string] $RLOGMCheckpoint = "",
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
    "--scene-mode", $SceneMode,
    "--hybrid-path-time-ms",
    $HybridPathTimeMs.ToString(
        [System.Globalization.CultureInfo]::InvariantCulture
    ),
    "--parking-planner", $ParkingPlanner
)
if ($ParkingPlanner -eq "rl_ogm") {
    if (-not $RLOGMCheckpoint -or -not (Test-Path -LiteralPath $RLOGMCheckpoint)) {
        throw "RL-OGM benchmark requires -RLOGMCheckpoint <latest.pt>."
    }
    $RLOGMCheckpoint = (Resolve-Path -LiteralPath $RLOGMCheckpoint).Path
    $arguments += @("--rl-ogm-checkpoint", $RLOGMCheckpoint)
}
if ($TestSlotIds) {
    $arguments += @("--test-slot-ids", $TestSlotIds)
}
if ($EpisodeIds) {
    $arguments += @("--episode-ids", $EpisodeIds)
}
if ($ExtraArgs) {
    $arguments += $ExtraArgs
}

$slotCount = if ($TestSlotIds) {
    @($TestSlotIds -split "," | Where-Object { $_.Trim() }).Count
}
elseif ($SceneMode -eq "collection-fixed") {
    31
}
else {
    16
}
$weatherCount = if ($WeatherSet -eq "core") { 1 } else { 3 }
$taskCount = if ($EpisodeIds) {
    @($EpisodeIds -split "," | Where-Object { $_.Trim() }).Count
}
else {
    $slotCount * 6 * $weatherCount * $Repeats
}
Write-Host "Paper-style CARLA parking benchmark"
Write-Host "  checkpoint : $Checkpoint"
Write-Host "  protocol   : $slotCount slots x 6 poses x $Repeats repeat(s)"
Write-Host "  scene      : $SceneMode"
Write-Host "  weather    : $WeatherSet"
Write-Host "  planner    : $ParkingPlanner"
Write-Host "  tasks      : $taskCount"
Write-Host ""

Set-Location -LiteralPath $Repo
& powershell.exe -ExecutionPolicy Bypass -File $Runner @arguments
exit $LASTEXITCODE
