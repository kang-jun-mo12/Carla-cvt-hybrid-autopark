[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $PythonArgs
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$CarlaRoot = if ($env:CARLA_ROOT) { $env:CARLA_ROOT } else { $Root }
$Python = if ($env:CARLA_PYTHON_EXE) { $env:CARLA_PYTHON_EXE } else { Join-Path $Root ".python370\python.exe" }
if (-not (Test-Path -LiteralPath $Python)) {
    $Python = Join-Path $Root ".venv370\Scripts\python.exe"
}
$CarlaPythonApi = Join-Path $CarlaRoot "WindowsNoEditor\PythonAPI\carla"
$EggCache = Join-Path $Root ".egg-cache"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Cannot find .python370\python.exe or .venv370\Scripts\python.exe. Run .\setup_carla_0915.ps1 first."
}

if (-not (Test-Path -LiteralPath $CarlaPythonApi)) {
    throw "Cannot find WindowsNoEditor\PythonAPI\carla. Extract CARLA 0.9.15 first."
}

New-Item -ItemType Directory -Force -Path $EggCache | Out-Null

$pythonPath = @($CarlaPythonApi)
$Dist = Join-Path $CarlaPythonApi "dist"
if (Test-Path -LiteralPath $Dist) {
    $Egg = Get-ChildItem -LiteralPath $Dist -Filter "carla-0.9.15-py3.7-win-amd64.egg" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($Egg) {
        $pythonPath += $Egg.FullName
    }
}

if ($env:PYTHONPATH) {
    $pythonPath += ($env:PYTHONPATH -split ";")
}

$env:PYTHONPATH = ($pythonPath | Where-Object { $_ } | Select-Object -Unique) -join ";"
$env:PYTHON_EGG_CACHE = $EggCache

if (-not $PythonArgs -or $PythonArgs.Count -eq 0) {
    & $Python --version
    exit $LASTEXITCODE
}

& $Python @PythonArgs
exit $LASTEXITCODE
