[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraInferenceArgs
)

$ErrorActionPreference = "Stop"

$Repo = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$BaseLauncher = Join-Path $Repo "start_model5.ps1"
$HopeCheckpoint = Join-Path $Repo "third_party\HOPE\src\log\exp\hope_original_pygame_tesla_20m_fast_v2_seed42\SAC_best.pt"

if (-not (Test-Path -LiteralPath $BaseLauncher)) {
    throw "Model 5 launcher not found: $BaseLauncher"
}
if (-not (Test-Path -LiteralPath $HopeCheckpoint)) {
    throw "Completed original-HOPE checkpoint not found: $HopeCheckpoint"
}

$HopeCheckpoint = (Resolve-Path -LiteralPath $HopeCheckpoint).Path
$LaunchArgs = @(
    "--parking-planner", "hope_sac",
    "--hope-checkpoint", $HopeCheckpoint,
    "--hope-stochastic-candidates", "3",
    "--parked-layout", "fixed"
)
$LaunchArgs += $ExtraInferenceArgs

Set-Location -LiteralPath $Repo
& $BaseLauncher @LaunchArgs
exit $LASTEXITCODE
