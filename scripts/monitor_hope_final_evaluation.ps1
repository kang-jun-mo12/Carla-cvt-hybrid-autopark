param(
    [string]$RunName = "hope_original_pygame_tesla_20m_fast_v2_seed42"
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$Host.UI.RawUI.WindowTitle = "HOPE FINAL EVALUATION LOG"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$LogPath = Join-Path $ProjectRoot ("logs\hope_original_tesla\{0}\training.stdout.log" -f $RunName)

if (-not (Test-Path -LiteralPath $LogPath)) {
    throw "Evaluation log was not found: $LogPath"
}

Clear-Host
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " HOPE FINAL EVALUATION - LIVE LOG" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Run: $RunName"
Write-Host "평가 순서: Extrem 2,000 -> Complex 2,000 -> Normal 2,000"
Write-Host "학습은 완료되었으며 현재는 가중치를 변경하지 않습니다."
Write-Host "창을 닫아도 평가 프로세스에는 영향이 없습니다."
Write-Host ""

Get-Content -LiteralPath $LogPath -Tail 45 -Wait
