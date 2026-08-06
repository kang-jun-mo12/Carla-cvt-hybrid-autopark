param(
    [Parameter(Mandatory = $true)]
    [string]$ParkBenchDir,
    [string]$StepsPerStage = "",
    [ValidateSet("paper", "carla-tesla-model3")]
    [string]$VehicleProfile = "carla-tesla-model3",
    [switch]$SmokeTest
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path (Split-Path -Parent $RepoRoot) ".venv-train311\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python 3.11 training environment not found: $Python"
}

$Arguments = @(
    (Join-Path $RepoRoot "scripts\train_ppo_constrained_parking.py"),
    "--parkbench-dir", $ParkBenchDir,
    "--vehicle-profile", $VehicleProfile
)
if ($StepsPerStage) {
    $Arguments += @("--steps-per-stage", $StepsPerStage)
}
if ($SmokeTest) {
    $Arguments += "--smoke-test"
}

& $Python @Arguments
exit $LASTEXITCODE

