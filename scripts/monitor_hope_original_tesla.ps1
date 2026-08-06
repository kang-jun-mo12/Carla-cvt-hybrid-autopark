param(
    [string]$RunName = "hope_original_pygame_tesla_20m_fast_v2_seed42",
    [int]$RefreshSeconds = 2,
    [switch]$Once
)

$ErrorActionPreference = "SilentlyContinue"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$Host.UI.RawUI.WindowTitle = "HOPE Tesla Training Dashboard"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$StatusPath = Join-Path $ProjectRoot (
    "third_party\HOPE\src\log\exp\" + $RunName + "\status.json"
)
$CheckpointDirectory = Join-Path $ProjectRoot (
    "third_party\HOPE\src\log\exp\" + $RunName
)
$lastStatus = $null

function Format-Percent([double]$Value) {
    return ("{0,5:N1}%" -f (100.0 * $Value))
}

function Format-Duration([double]$Seconds) {
    if ($Seconds -lt 0 -or [double]::IsNaN($Seconds)) { return "계산 중" }
    $duration = [TimeSpan]::FromSeconds($Seconds)
    if ($duration.TotalDays -ge 1.0) {
        return ("{0}일 {1:00}시간 {2:00}분" -f [math]::Floor($duration.TotalDays), $duration.Hours, $duration.Minutes)
    }
    return ("{0:00}시간 {1:00}분" -f [math]::Floor($duration.TotalHours), $duration.Minutes)
}

while ($true) {
    if (Test-Path -LiteralPath $StatusPath) {
        try {
            $lastStatus = Get-Content -LiteralPath $StatusPath -Raw -Encoding UTF8 | ConvertFrom-Json
        } catch {
            # Keep the previous valid snapshot while the trainer atomically refreshes JSON.
        }
    }

    Clear-Host
    Write-Host "================================================================================" -ForegroundColor Cyan
    Write-Host " HOPE Pygame FAST + CARLA Tesla Model 3 | BEV 20m x 20m" -ForegroundColor Cyan
    Write-Host "================================================================================" -ForegroundColor Cyan

    if ($null -eq $lastStatus) {
        Write-Host "상태 파일을 기다리는 중입니다." -ForegroundColor Yellow
        Write-Host $StatusPath
        Start-Sleep -Seconds $RefreshSeconds
        continue
    }

    $statusFile = Get-Item -LiteralPath $StatusPath
    $ageSeconds = ((Get-Date) - $statusFile.LastWriteTime).TotalSeconds
    $health = if ($ageSeconds -le 60) { "정상 실행" } else { "로그 갱신 지연" }
    $healthColor = if ($ageSeconds -le 60) { "Green" } else { "Yellow" }
    $progress = 100.0 * [double]$lastStatus.episode / [math]::Max(1.0, [double]$lastStatus.target_episodes)
    $finishAt = (Get-Date).AddSeconds([double]$lastStatus.eta_seconds)
    $nextCheckpoint = [math]::Ceiling(([double]$lastStatus.episode + 1.0) / 2000.0) * 2000

    Write-Host ("실행 상태: {0}  |  마지막 갱신: {1:HH:mm:ss}" -f $health, $statusFile.LastWriteTime) -ForegroundColor $healthColor
    Write-Host ("진행: Episode {0:N0} / {1:N0} ({2:N2}%)  |  Environment step {3:N0}" -f `
        $lastStatus.episode, $lastStatus.target_episodes, $progress, $lastStatus.environment_steps)
    Write-Host ("BEV: {0:N1}m x {0:N1}m | {1:N0} x {1:N0} -> 64 x 64 | {2:N4}m/cell" -f `
        $lastStatus.bev_size_m, $lastStatus.bev_raw_size_px,
        $lastStatus.bev_resolution_m_per_cell)
    Write-Host ("가속: 직접 BEV {0} | 폐형식 동역학 {1}" -f `
        $lastStatus.fast_ego_render, $lastStatus.fast_kinematics)
    Write-Host "       Action Mask·Replay batch 벡터화 적용"
    Write-Host ("다음 체크포인트: Episode {0:N0}" -f $nextCheckpoint)
    Write-Host ""

    Write-Host "성공률 (각 난이도 최근 최대 100회)" -ForegroundColor White
    Write-Host ("  전체     {0}" -f (Format-Percent ([double]$lastStatus.recent_100_success)))
    Write-Host ("  Normal   {0}" -f (Format-Percent ([double]$lastStatus.family_recent_100_success.Normal)))
    Write-Host ("  Complex  {0}" -f (Format-Percent ([double]$lastStatus.family_recent_100_success.Complex)))
    Write-Host ("  Extreme  {0}" -f (Format-Percent ([double]$lastStatus.family_recent_100_success.Extrem)))
    Write-Host ""

    Write-Host "학습기" -ForegroundColor White
    if (-not [bool]$lastStatus.warmup_complete) {
        Write-Host ("  Replay warmup: {0:N0} / 10,240 transition" -f $lastStatus.replay_size) -ForegroundColor Yellow
        Write-Host "  Actor/Critic loss: warmup 완료 후 표시"
    } elseif ($null -eq $lastStatus.actor_loss_recent_100 -or $null -eq $lastStatus.critic_loss_recent_100) {
        Write-Host "  Actor/Critic loss: 첫 update 결과를 기다리는 중" -ForegroundColor Yellow
        Write-Host ("  Alpha: {0:N7}  |  Replay: {1:N0} / 10,240" -f `
            $lastStatus.alpha, $lastStatus.replay_size)
    } else {
        Write-Host ("  Actor loss: {0:N6}  |  Critic loss: {1:N6}" -f `
            $lastStatus.actor_loss_recent_100, $lastStatus.critic_loss_recent_100)
        Write-Host ("  Alpha: {0:N7}  |  Replay: {1:N0} / 10,240" -f `
            $lastStatus.alpha, $lastStatus.replay_size)
    }
    Write-Host ("  최근 50회 평균 reward: {0:N3}" -f $lastStatus.average_reward_recent_50)
    Write-Host ""

    Write-Host "속도와 예상 시간" -ForegroundColor White
    Write-Host ("  {0:N1} step/s  |  {1:N3} episode/s" -f `
        $lastStatus.steps_per_second, $lastStatus.episodes_per_second)
    Write-Host ("  남은 시간: {0}" -f (Format-Duration ([double]$lastStatus.eta_seconds)) )
    Write-Host ("  현재 속도 기준 완료: {0:yyyy-MM-dd HH:mm}" -f $finishAt)
    Write-Host ""

    $latestColor = if ([bool]$lastStatus.latest_success) { "Green" } else { "Yellow" }
    Write-Host "가장 최근 에피소드" -ForegroundColor White
    Write-Host ("  {0} | {1} | {2:N0} decision | reward {3:N3}" -f `
        $lastStatus.latest_family, $lastStatus.latest_status,
        $lastStatus.latest_episode_steps, $lastStatus.latest_reward) -ForegroundColor $latestColor
    Write-Host ""
    Write-Host "종료: Ctrl+C  |  이 창을 닫아도 학습은 계속됩니다." -ForegroundColor DarkGray

    if ($Once) { break }
    Start-Sleep -Seconds $RefreshSeconds
}
