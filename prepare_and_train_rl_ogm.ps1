param(
    [int]$TotalSteps = 500000,
    [string]$Device = "auto",
    [string]$OutputDir = "checkpoints/rl_ogm_static",
    [string]$Resume = "",
    [string]$ActorInit = "",
    [string]$PretrainedEncoder = "",
    [string]$ParkingMap = "",
    [int]$BatchSize = 128,
    [int]$UpdateEvery = 10,
    [int]$UpdatesPerStep = 1,
    [int]$PolicyDelay = 2,
    [int]$CurriculumStartStage = 0,
    [int]$ResumeReplayMinTransitions = 4096,
    [double]$MasteryProbeProbability = 0.25,
    [double]$CurriculumSuccessThreshold = 0.97,
    [switch]$ContinueUntilFinalMastery,
    [int]$ScenarioWorkers = 8,
    [ValidateSet("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")]
    [string]$CompileMode = "default"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path (Split-Path -Parent $RepoRoot) ".venv-train311\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python 3.11 training environment not found: $Python"
}
$Arguments = @(
    (Join-Path $RepoRoot "scripts\train_rl_ogm_static.py"),
    "--total-steps", $TotalSteps,
    "--device", $Device,
    "--output-dir", $OutputDir,
    "--batch-size", $BatchSize,
    "--update-every", $UpdateEvery,
    "--updates-per-step", $UpdatesPerStep,
    "--policy-delay", $PolicyDelay,
    "--curriculum-start-stage", $CurriculumStartStage,
    "--resume-replay-min-transitions", $ResumeReplayMinTransitions,
    "--mastery-probe-probability", $MasteryProbeProbability,
    "--curriculum-success-threshold", $CurriculumSuccessThreshold,
    "--scenario-workers", $ScenarioWorkers,
    "--compile-mode", $CompileMode
)
if ($ContinueUntilFinalMastery) {
    $Arguments += "--continue-until-final-mastery"
}
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}
if ($ActorInit) {
    $Arguments += @("--actor-init", $ActorInit)
}
if ($PretrainedEncoder) {
    $Arguments += @("--pretrained-encoder", $PretrainedEncoder)
}
if ($ParkingMap) {
    $Arguments += @("--parking-map", $ParkingMap)
}
& $Python @Arguments
exit $LASTEXITCODE
