param(
    [Parameter(Mandatory = $true)][string]$PipelineDir,
    [Parameter(Mandatory = $true)][string]$DatasetDir,
    [Parameter(Mandatory = $true)][string]$PretrainDir,
    [Parameter(Mandatory = $true)][string]$TrainingDir,
    [int]$TotalScenes = 20000,
    [int]$TotalSteps = 500000,
    [int]$RefreshSeconds = 5
)

$ErrorActionPreference = "SilentlyContinue"
$Host.UI.RawUI.WindowTitle = "RL-OGM 단일 OGM 사전학습 + SAC 모니터"
while ($true) {
    Clear-Host
    Write-Host "RL-OGM 단일 OGM 사전학습 + SAC" -ForegroundColor Cyan
    Write-Host ("확인 시각: {0}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
    Write-Host ""

    $stderrPath = Join-Path $PipelineDir "pipeline.stderr.log"
    $stderrBytes = if (Test-Path -LiteralPath $stderrPath) { (Get-Item -LiteralPath $stderrPath).Length } else { 0 }

    $trainingLog = Join-Path $TrainingDir "train.jsonl"
    $pretrainLog = Join-Path $PretrainDir "pretrain.jsonl"
    if (Test-Path -LiteralPath $trainingLog) {
        $last = Get-Content -LiteralPath $trainingLog -Tail 1 | ConvertFrom-Json
        $pretrainSummary = $null
        if (Test-Path -LiteralPath $pretrainLog) {
            $pretrainSummary = Get-Content -LiteralPath $pretrainLog -Tail 1 | ConvertFrom-Json
        }
        $percent = 100.0 * [double]$last.environment_steps / [math]::Max(1, $TotalSteps)
        Write-Host "단계: SAC 본학습" -ForegroundColor Green
        if ($null -ne $pretrainSummary) {
            Write-Host ("인코더 사전학습 완료: Epoch {0}/{1}, 검증 loss {2:N4}, RS 정확도 {3:P1}" -f $pretrainSummary.epoch, $pretrainSummary.epochs, $pretrainSummary.validation.loss, $pretrainSummary.validation.connector_accuracy) -ForegroundColor DarkGreen
        }
        Write-Host ("환경 스텝: {0:N0} / {1:N0} ({2:N2}%)" -f $last.environment_steps, $TotalSteps, $percent)
        Write-Host ("업데이트: {0:N0}   에피소드: {1:N0}   커리큘럼: {2}" -f $last.update_steps, $last.episode, $last.stage_name)
        if ([int]$last.environment_steps -lt 10000) {
            Write-Host ("현재: 리플레이 워밍업 ({0:N0}/10,000), 정책 업데이트는 10,000스텝부터 시작" -f $last.environment_steps) -ForegroundColor Yellow
        }
        else {
            Write-Host ("학습 대상 커리큘럼 성공률: {0:P1}" -f $last.stage_success_rate)
        }
        Write-Host ("현재 진행 중 에피소드 누적 보상: {0:N2}" -f $last.episode_reward)
        if ($null -ne $last.timing) {
            Write-Host ("최근 처리 속도: {0:N2} environment step/s" -f $last.timing.environment_steps_per_s)
        }
        if ($null -ne $last.critic_loss) {
            Write-Host ("Critic loss: {0:N3}   Actor loss: {1:N3}   Alpha: {2:N4}" -f $last.critic_loss, $last.actor_loss, $last.alpha)
        }
    }
    elseif (Test-Path -LiteralPath $pretrainLog) {
        $last = Get-Content -LiteralPath $pretrainLog -Tail 1 | ConvertFrom-Json
        $percent = 100.0 * [double]$last.epoch / [math]::Max(1, [double]$last.epochs)
        Write-Host "단계: CNN+Transformer 인코더 사전학습" -ForegroundColor Yellow
        Write-Host ("Epoch: {0} / {1} ({2:N1}%)" -f $last.epoch, $last.epochs, $percent)
        Write-Host ("Train loss: {0:N4}   Validation loss: {1:N4}" -f $last.train.loss, $last.validation.loss)
        Write-Host ("점유 MAE: {0:N4}   Clearance MAE: {1:N4}" -f $last.validation.occupancy_abs, $last.validation.clearance_abs)
        Write-Host ("RS 연결 분류 정확도: {0:P1}" -f $last.validation.connector_accuracy)
    }
    else {
        $shards = @(Get-ChildItem -LiteralPath $DatasetDir -File -Filter "shard_*.npz")
        $scenes = [math]::Min($TotalScenes, $shards.Count * 256)
        $percent = 100.0 * [double]$scenes / [math]::Max(1, $TotalScenes)
        Write-Host "단계: Town05 절차 장면 생성" -ForegroundColor Yellow
        Write-Host ("장면: 약 {0:N0} / {1:N0} ({2:N1}%)" -f $scenes, $TotalScenes, $percent)
        Write-Host ("완료 shard: {0} / {1}" -f $shards.Count, [math]::Ceiling($TotalScenes / 256.0))
    }

    Write-Host ""
    Write-Host ("오류 로그 크기: {0} bytes" -f $stderrBytes) -ForegroundColor $(if ($stderrBytes -eq 0) { "DarkGray" } else { "Red" })
    if ($stderrBytes -gt 0) {
        Get-Content -LiteralPath $stderrPath -Tail 8 | ForEach-Object { Write-Host $_ -ForegroundColor Red }
    }
    Write-Host ""
    Write-Host "이 창을 닫아도 백그라운드 학습은 계속됩니다." -ForegroundColor DarkGray
    Start-Sleep -Seconds ([math]::Max(2, $RefreshSeconds))
}
