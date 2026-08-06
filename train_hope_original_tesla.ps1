param(
    [int]$TrainEpisodes = 100000,
    [int]$PretrainSamples = 12000,
    [int]$PretrainEpochs = 20,
    [int]$PretrainBatchSize = 256,
    [int]$FinalEvalEpisodes = 2000,
    [string]$RunName = "hope_original_pygame_tesla_20m_fast_v2_seed42",
    [string]$AgentCheckpoint = "",
    [string]$TrainingStateCheckpoint = "",
    [int]$EpisodeOffset = 0,
    [int]$EnvironmentStepOffset = 0,
    [int]$PriorSuccesses = 0,
    [int]$ResumeCriticOnlySteps = 5000,
    [int]$ResumeActorRampSteps = 20000,
    [double]$ResumeActorStartLrScale = 0.05,
    [int]$RuntimeCheckpointInterval = 2000,
    [switch]$SkipPretrain,
    [switch]$ShowPygame
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = Split-Path -Parent $ProjectRoot
$Python = Join-Path $WorkspaceRoot ".venv-train311\Scripts\python.exe"
$HopeSource = Join-Path $ProjectRoot "third_party\HOPE\src"
$PretrainScript = Join-Path $ProjectRoot "scripts\pretrain_hope_original_tesla_bev.py"
$Autoencoder = Join-Path $ProjectRoot "checkpoints\hope_original_tesla_20m_fast\autoencoder.pt"
$RunLogDir = Join-Path $ProjectRoot ("logs\hope_original_tesla\" + $RunName)
$StdoutLog = Join-Path $RunLogDir "training.stdout.log"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $HopeSource)) {
    throw "Vendored HOPE source not found: $HopeSource"
}

New-Item -ItemType Directory -Force -Path $RunLogDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $RunLogDir "matplotlib") | Out-Null

$env:HOPE_VEHICLE_PROFILE = "tesla_model3"
$env:HOPE_INCLUDE_DLP = "0"
$env:HOPE_FAST_EGO_RENDER = "1"
$env:HOPE_FAST_KINEMATICS = "1"
$env:HOPE_REWARD_PLOT_INTERVAL = "1000"
$env:HOPE_RUN_NAME = $RunName
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
$env:MPLBACKEND = "Agg"
$env:MPLCONFIGDIR = Join-Path $RunLogDir "matplotlib"
if (-not $ShowPygame) {
    $env:SDL_VIDEODRIVER = "dummy"
}

Write-Host "============================================================"
Write-Host " HOPE ORIGINAL PYGAME + CARLA TESLA MODEL 3"
Write-Host "============================================================"
Write-Host "Run:              $RunName"
Write-Host "Episodes:         $TrainEpisodes"
if ($EpisodeOffset -gt 0) {
    Write-Host "Resume:           episode $EpisodeOffset -> $TrainEpisodes"
    Write-Host "Agent checkpoint: $AgentCheckpoint"
    if (-not [string]::IsNullOrWhiteSpace($TrainingStateCheckpoint)) {
        Write-Host "Runtime state:    $TrainingStateCheckpoint"
    } else {
        Write-Host "Warm resume:      replay refill -> critic-only $ResumeCriticOnlySteps steps -> actor ramp $ResumeActorRampSteps steps"
    }
}
Write-Host "Scenario families: Normal, Complex, Extrem (procedural only)"
Write-Host "Simulator:        original HOPE Tactics2D/Pygame"
Write-Host "Vehicle profile:  tesla_model3"
Write-Host "BEV pipeline:     20m x 20m | 200 x 200 -> 64 x 64"
Write-Host "Runtime:          direct ego render + exact closed-form kinematics"
Write-Host "Training log:     $StdoutLog"
Write-Host "TensorBoard:      $HopeSource\log\exp\$RunName"
Write-Host ""

if (-not $SkipPretrain) {
    Write-Host "[1/2] Adapting the original HOPE Pygame auto-encoder to Tesla geometry..."
    & $Python $PretrainScript `
        --samples $PretrainSamples `
        --epochs $PretrainEpochs `
        --batch-size $PretrainBatchSize `
        --output $Autoencoder
    if ($LASTEXITCODE -ne 0) {
        throw "Tesla Pygame auto-encoder pretraining failed with exit code $LASTEXITCODE"
    }
} elseif (-not (Test-Path -LiteralPath $Autoencoder)) {
    throw "-SkipPretrain was supplied but checkpoint is missing: $Autoencoder"
}

Write-Host ""
if ($EpisodeOffset -gt 0) {
    Write-Host "[2/2] Resuming original HOPE SAC training from checkpoint..."
} else {
    Write-Host "[2/2] Starting original HOPE SAC training from new actor/critic weights..."
}
Push-Location $HopeSource
try {
    $SavedErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $TrainingArguments = @(
        ".\train\train_HOPE_sac.py",
        "--img_ckpt", $Autoencoder,
        "--train_episode", $TrainEpisodes,
        "--eval_episode", $FinalEvalEpisodes,
        "--episode_offset", $EpisodeOffset,
        "--environment_step_offset", $EnvironmentStepOffset,
        "--prior_successes", $PriorSuccesses,
        "--resume_critic_only_steps", $ResumeCriticOnlySteps,
        "--resume_actor_ramp_steps", $ResumeActorRampSteps,
        "--resume_actor_start_lr_scale", $ResumeActorStartLrScale,
        "--runtime_checkpoint_interval", $RuntimeCheckpointInterval
    )
    if (-not [string]::IsNullOrWhiteSpace($AgentCheckpoint)) {
        $TrainingArguments += @("--agent_ckpt", $AgentCheckpoint)
    }
    if (-not [string]::IsNullOrWhiteSpace($TrainingStateCheckpoint)) {
        $TrainingArguments += @("--training_state_ckpt", $TrainingStateCheckpoint)
    }
    & $Python @TrainingArguments 2>&1 | Tee-Object -FilePath $StdoutLog -Append
    $TrainingExitCode = $LASTEXITCODE
    $ErrorActionPreference = $SavedErrorActionPreference
} finally {
    $ErrorActionPreference = "Stop"
    Pop-Location
}
if ($TrainingExitCode -ne 0) {
    throw "HOPE SAC training failed with exit code $TrainingExitCode"
}

Write-Host "Training completed: $RunName"
