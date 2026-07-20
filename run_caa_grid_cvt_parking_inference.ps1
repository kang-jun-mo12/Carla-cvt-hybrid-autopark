[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $InferenceArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runner = Join-Path $Root "run_carla_python370.ps1"
$Script = Join-Path $Root "scripts\run_caa_grid_cvt_parking_inference.py"

if (-not (Test-Path -LiteralPath $Runner)) {
    throw "Cannot find run_carla_python370.ps1"
}
if (-not (Test-Path -LiteralPath $Script)) {
    throw "Cannot find scripts\run_caa_grid_cvt_parking_inference.py"
}

& $Runner $Script @InferenceArgs
exit $LASTEXITCODE
