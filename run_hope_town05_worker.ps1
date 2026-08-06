[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $Checkpoint,
    [string] $Device = "cuda",
    [string] $HostName = "127.0.0.1",
    [int] $Port = 5011,
    [string] $AuthKey = "hope-town05"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = Split-Path -Parent $RepoRoot
$Python = Join-Path $WorkspaceRoot ".venv-train311\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Training Python was not found: $Python" }
if (-not (Test-Path -LiteralPath $Checkpoint)) { throw "Checkpoint was not found: $Checkpoint" }

Push-Location $RepoRoot
try {
    & $Python -m scripts.hope_town05.serve_worker `
        --checkpoint $Checkpoint --device $Device --host $HostName --port $Port --authkey $AuthKey
    exit $LASTEXITCODE
}
finally { Pop-Location }
