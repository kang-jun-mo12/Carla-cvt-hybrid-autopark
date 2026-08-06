param(
    [string]$Device = "auto",
    [string]$OutputDir = "checkpoints/rl_ogm_carla",
    [string]$Resume = "",
    [int]$Port = 47674,
    [int]$BatchSize = 128,
    [int]$UpdateEvery = 2,
    [int]$UpdatesPerStep = 1,
    [int]$PolicyDelay = 2,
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
    (Join-Path $RepoRoot "scripts\rl_ogm_carla_training_worker.py"),
    "--device", $Device,
    "--output-dir", $OutputDir,
    "--port", $Port,
    "--batch-size", $BatchSize,
    "--update-every", $UpdateEvery,
    "--updates-per-step", $UpdatesPerStep,
    "--policy-delay", $PolicyDelay,
    "--compile-mode", $CompileMode
)
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}
& $Python @Arguments
exit $LASTEXITCODE
