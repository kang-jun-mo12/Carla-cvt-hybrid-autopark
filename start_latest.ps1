[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $InferenceArgs
)

$ErrorActionPreference = "Stop"
$Launcher = Join-Path $PSScriptRoot "start_model5.ps1"

if (-not (Test-Path -LiteralPath $Launcher)) {
    throw "Latest-model launcher not found: $Launcher"
}

& $Launcher @InferenceArgs
exit $LASTEXITCODE
