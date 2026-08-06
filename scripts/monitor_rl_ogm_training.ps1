param(
    [Parameter(Mandatory = $true)]
    [string]$RunDir,
    [int]$TotalSteps = 500000,
    [int]$RefreshSeconds = 5,
    [switch]$Once
)

$ErrorActionPreference = "SilentlyContinue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$Host.UI.RawUI.WindowTitle = "RL-OGM 핵심 학습 현황"

$DefaultWarmupSteps = 10240
$ResolvedConfigPath = Join-Path $RunDir "resolved_config.json"
$TrainLogPath = Join-Path $RunDir "train.jsonl"
$EpisodeLogPath = Join-Path $RunDir "episodes.jsonl"
$TrainingErrorPath = Join-Path $RunDir "training.stderr.log"
$LegacyErrorPath = Join-Path $RunDir "stderr.log"

function Format-Percent([double]$Value) {
    return "{0:N1}%" -f (100.0 * $Value)
}

function Get-SuccessText([object[]]$Items) {
    $Values = @($Items)
    if ($Values.Count -eq 0) {
        return "표본 축적 중"
    }
    $Successes = @($Values | Where-Object { $_.success }).Count
    return "{0}/{1} ({2})" -f $Successes, $Values.Count, `
        (Format-Percent ($Successes / [double]$Values.Count))
}

function Format-Duration([double]$Seconds) {
    if ([double]::IsInfinity($Seconds) -or [double]::IsNaN($Seconds) -or $Seconds -lt 0.0) {
        return "계산 중"
    }
    $Span = [TimeSpan]::FromSeconds($Seconds)
    if ($Span.TotalDays -ge 1.0) {
        return "{0:N0}일 {1:00}시간 {2:00}분" -f `
            [math]::Floor($Span.TotalDays), $Span.Hours, $Span.Minutes
    }
    if ($Span.TotalHours -ge 1.0) {
        return "{0:N0}시간 {1:00}분" -f [math]::Floor($Span.TotalHours), $Span.Minutes
    }
    return "{0:N0}분" -f [math]::Ceiling($Span.TotalMinutes)
}

function Get-RecentNumericProperty([object[]]$Entries, [string]$Name) {
    $Values = @($Entries)
    for ($Index = $Values.Count - 1; $Index -ge 0; $Index--) {
        $Property = $Values[$Index].PSObject.Properties[$Name]
        if ($null -ne $Property -and $null -ne $Property.Value) {
            return [double]$Property.Value
        }
    }
    return $null
}

function Format-Loss([object]$Value, [int]$Decimals = 3) {
    if ($null -eq $Value) {
        return "아직 없음"
    }
    return ([double]$Value).ToString("N$Decimals")
}

function Get-StageLabel([string]$Name) {
    switch ($Name) {
        "geometry_bootstrap_no_ped" { return "기본 직각주차 적응" }
        "perpendicular_core_no_ped" { return "직각주차 핵심 + 일부 전방위" }
        "perpendicular_omni_no_ped" { return "직각주차 전방위" }
        "parallel_normal_no_ped" { return "직각·평행 혼합주차" }
        "mixed_static_pedestrians" { return "정적 보행자 포함 혼합주차" }
        "mixed_pedestrian_detours" { return "보행자 우회 포함 혼합주차" }
        "full_extreme" { return "최종 극한 난이도" }
        default { return $Name }
    }
}

function Get-GroupLabel([string]$Name) {
    switch ($Name) {
        "perpendicular_standard" { return "직각주차 기본" }
        "perpendicular_omnidirectional" { return "직각주차 전방위" }
        "parallel_standard" { return "평행주차 기본" }
        "parallel_omnidirectional" { return "평행주차 전방위" }
        "pedestrian_detour" { return "보행자 우회" }
        default { return $Name }
    }
}

function Get-GpuStatus {
    $Line = & nvidia-smi `
        --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu `
        --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if (-not $Line) {
        return $null
    }
    $Parts = @($Line -split "," | ForEach-Object { $_.Trim() })
    if ($Parts.Count -lt 4) {
        return $null
    }
    return [pscustomobject]@{
        Utilization = [double]$Parts[0]
        MemoryUsed = [double]$Parts[1]
        MemoryTotal = [double]$Parts[2]
        Temperature = [double]$Parts[3]
    }
}

function Show-Dashboard {
    Clear-Host
    $Now = Get-Date
    $Resolved = $null
    $WarmupSteps = $DefaultWarmupSteps
    if (Test-Path -LiteralPath $ResolvedConfigPath) {
        $Resolved = Get-Content -LiteralPath $ResolvedConfigPath -Raw | ConvertFrom-Json
        if ($null -ne $Resolved.sac.warmup_steps) {
            $WarmupSteps = [int]$Resolved.sac.warmup_steps
        }
    }

    $TrainEntries = @()
    if (Test-Path -LiteralPath $TrainLogPath) {
        $TrainEntries = @(
            Get-Content -LiteralPath $TrainLogPath -Tail 12 |
                ForEach-Object { $_ | ConvertFrom-Json }
        )
    }
    $Entry = $TrainEntries | Select-Object -Last 1

    $EpisodePool = @()
    if (Test-Path -LiteralPath $EpisodeLogPath) {
        $EpisodePool = @(
            Get-Content -LiteralPath $EpisodeLogPath -Tail 2000 |
                ForEach-Object { $_ | ConvertFrom-Json }
        )
    }
    $Latest = $EpisodePool | Select-Object -Last 1

    $SummarySteps = if ($null -ne $Entry) { [int]$Entry.environment_steps } else { 0 }
    $LiveSteps = if ($null -ne $Latest) {
        [math]::Max($SummarySteps, [int]$Latest.environment_steps)
    } else {
        $SummarySteps
    }
    $CurrentStage = if ($null -ne $Entry) {
        [int]$Entry.stage
    } elseif ($null -ne $Latest) {
        [int]$Latest.stage
    } else {
        0
    }
    $StageName = if ($null -ne $Entry) {
        [string]$Entry.stage_name
    } elseif ($null -ne $Latest) {
        [string]$Latest.scenario_family
    } else {
        "초기화 중"
    }
    $StageLabel = Get-StageLabel $StageName

    $Curriculum = @()
    if ($null -ne $Resolved.scenario_feasibility.curriculum) {
        $Curriculum = @($Resolved.scenario_feasibility.curriculum)
    }
    $StageConfig = if ($CurrentStage -ge 0 -and $CurrentStage -lt $Curriculum.Count) {
        $Curriculum[$CurrentStage]
    } else {
        $null
    }
    $FinalStageIndex = [math]::Max(0, $Curriculum.Count - 1)

    $IsWarmup = $LiveSteps -lt $WarmupSteps
    $Phase = if ($IsWarmup) { "워밍업" } else { "SAC 정책 학습" }
    $StageEpisodes = @(
        $EpisodePool | Where-Object {
            $RecordedStage = if ($null -ne $_.scenario_stage) {
                [int]$_.scenario_stage
            } else {
                [int]$_.stage
            }
            $RecordedStage -eq $CurrentStage -and -not $_.advanced
        }
    )
    $StageRecent100 = @($StageEpisodes | Select-Object -Last 100)
    $PolicyEpisodes = if ($IsWarmup) {
        @($StageEpisodes | Where-Object { -not $_.initial_direct_connector })
    } else {
        @($StageEpisodes | Where-Object { $_.curriculum_eligible })
    }
    $PolicyRecent20 = @($PolicyEpisodes | Select-Object -Last 20)
    $PolicyRecent100 = @($PolicyEpisodes | Select-Object -Last 100)

    $RollingSteps = 0.0
    $RollingSeconds = 0.0
    foreach ($Row in $TrainEntries) {
        if ($null -ne $Row.timing -and [double]$Row.timing.interval_s -gt 0.0) {
            $RollingSteps += [double]$Row.timing.interval_environment_steps
            $RollingSeconds += [double]$Row.timing.interval_s
        }
    }
    $Rate = if ($RollingSeconds -gt 0.0) { $RollingSteps / $RollingSeconds } else { 0.0 }
    $RemainingSteps = [math]::Max(0, $TotalSteps - $LiveSteps)
    $RemainingSeconds = if ($Rate -gt 0.0) {
        $RemainingSteps / $Rate
    } else {
        [double]::PositiveInfinity
    }
    $Eta = if ([double]::IsInfinity($RemainingSeconds)) {
        "계산 중"
    } else {
        $Now.AddSeconds($RemainingSeconds).ToString("MM-dd HH:mm")
    }
    $Progress = $LiveSteps / [double][math]::Max(1, $TotalSteps)

    $ErrorLogPath = if (Test-Path -LiteralPath $TrainingErrorPath) {
        $TrainingErrorPath
    } else {
        $LegacyErrorPath
    }
    $ErrorBytes = if (Test-Path -LiteralPath $ErrorLogPath) {
        (Get-Item -LiteralPath $ErrorLogPath).Length
    } else {
        0
    }
    $LatestActivity = $null
    foreach ($Path in @($EpisodeLogPath, $TrainLogPath)) {
        if (Test-Path -LiteralPath $Path) {
            $WriteTime = (Get-Item -LiteralPath $Path).LastWriteTime
            if ($null -eq $LatestActivity -or $WriteTime -gt $LatestActivity) {
                $LatestActivity = $WriteTime
            }
        }
    }
    $ActivityAge = if ($null -ne $LatestActivity) {
        ($Now - $LatestActivity).TotalSeconds
    } else {
        [double]::PositiveInfinity
    }
    $Health = if ($ErrorBytes -gt 0) {
        "오류 확인 필요"
    } elseif ($ActivityAge -le 300.0) {
        "정상 실행"
    } else {
        "로그 갱신 지연"
    }
    $HealthColor = if ($ErrorBytes -gt 0 -or $ActivityAge -gt 300.0) { "Red" } else { "Green" }

    $CriticLoss = Get-RecentNumericProperty $TrainEntries "critic_loss"
    $ActorLoss = Get-RecentNumericProperty $TrainEntries "actor_loss"
    $BcLoss = if ($IsWarmup) {
        Get-RecentNumericProperty $TrainEntries "expert_pretrain_loss"
    } else {
        Get-RecentNumericProperty $TrainEntries "expert_bc_loss"
    }
    $Alpha = Get-RecentNumericProperty $TrainEntries "alpha"
    $Gpu = Get-GpuStatus

    Write-Host "===============================================================================" -ForegroundColor DarkGray
    Write-Host " RL-OGM 핵심 학습 현황" -ForegroundColor Cyan
    Write-Host (" {0}  |  " -f $Now.ToString("yyyy-MM-dd HH:mm:ss")) -NoNewline
    Write-Host $Health -ForegroundColor $HealthColor
    Write-Host "===============================================================================" -ForegroundColor DarkGray

    Write-Host ("[진행] {0:N0} / {1:N0} step ({2})  |  Episode {3:N0}  |  Update {4:N0}" -f `
        $LiveSteps, $TotalSteps, (Format-Percent $Progress), `
        $(if ($null -ne $Latest) { [int]$Latest.episode } else { 0 }), `
        $(if ($null -ne $Entry) { [int]$Entry.update_steps } else { 0 })) -ForegroundColor Cyan
    Write-Host ("[시간] 최근 {0:N0} step 평균 {1:N2} step/s  |  남은 시간 {2}  |  예상 완료 {3}" -f `
        $RollingSteps, $Rate, (Format-Duration $RemainingSeconds), $Eta) -ForegroundColor Yellow

    Write-Host ""
    Write-Host ("[단계] Stage {0}/{1}  |  {2}  |  {3}" -f `
        $CurrentStage, $FinalStageIndex, $StageLabel, $Phase) -ForegroundColor Magenta
    if ($null -ne $StageConfig) {
        Write-Host ("[구성] 평행 {0}  |  직각 전방위 {1}  |  평행 전방위 {2}  |  보행자 최대 {3}명  |  강제 우회 {4}" -f `
            (Format-Percent ([double]$StageConfig.parallel_probability)), `
            (Format-Percent ([double]$StageConfig.perpendicular_omnidirectional_probability)), `
            (Format-Percent ([double]$StageConfig.parallel_omnidirectional_probability)), `
            [int]$StageConfig.pedestrian_max_count, `
            (Format-Percent ([double]$StageConfig.pedestrian_route_block_probability)))
    }
    if ($null -ne $Latest) {
        $ParkingLabel = if ($Latest.parking_type -eq "parallel") { "평행주차" } else { "직각주차" }
        $Outcome = if ($Latest.success) { "성공" } else { "실패" }
        $CaseLabel = if ($Latest.initial_direct_connector) { "RS 즉시 연결" } else { "RL 기동 필요" }
        $OutcomeColor = if ($Latest.success) { "Green" } else { "Yellow" }
        Write-Host "[최근 표본] " -NoNewline
        Write-Host $Outcome -NoNewline -ForegroundColor $OutcomeColor
        Write-Host ("  |  {0}/{1}  |  {2}  |  목표 {3}  |  차량 {4}대·보행자 {5}명" -f `
            $ParkingLabel, [string]$Latest.paper_difficulty, $CaseLabel, `
            [string]$Latest.target_slot_id, [int]$Latest.parked_vehicle_count, `
            [int]$Latest.pedestrian_count)
    }

    Write-Host ""
    Write-Host ("[성공률] 정책 최근 20회: {0}  |  최근 최대 100회: {1}" -f `
        (Get-SuccessText $PolicyRecent20), (Get-SuccessText $PolicyRecent100)) -ForegroundColor Green
    Write-Host ("[참고값] 현재 단계 전체 장면 최근 {0}회: {1}" -f `
        $StageRecent100.Count, (Get-SuccessText $StageRecent100)) -ForegroundColor DarkGray
    if ($null -ne $Entry.mastery) {
        foreach ($Property in $Entry.mastery.groups.PSObject.Properties) {
            $Gate = $Property.Value
            $GateState = if ($Gate.complete) { "통과" } else { "학습 중" }
            Write-Host ("[승급 평가] {0}: {1}/{2} 성공 ({3})  |  목표 {4}/{5}  |  {6}" -f `
                (Get-GroupLabel ([string]$Property.Name)), [int]$Gate.successes, [int]$Gate.samples, `
                (Format-Percent ([double]$Gate.success_rate)), [int]$Gate.required_successes, `
                [int]$Gate.required_samples, $GateState) -ForegroundColor Magenta
        }
    }

    Write-Host ""
    if ($IsWarmup) {
        Write-Host ("[Loss] Actor BC {0}  |  SAC Critic/Actor는 {1:N0} step부터 시작" -f `
            (Format-Loss $BcLoss 4), $WarmupSteps) -ForegroundColor Cyan
    } else {
        Write-Host ("[Loss] Critic {0}  |  Actor {1}  |  Expert BC {2}  |  Alpha {3}" -f `
            (Format-Loss $CriticLoss 3), (Format-Loss $ActorLoss 3), `
            (Format-Loss $BcLoss 4), (Format-Loss $Alpha 4)) -ForegroundColor Cyan
    }
    if ($null -ne $Gpu) {
        Write-Host ("[GPU] {0:N0}%  |  VRAM {1:N0}/{2:N0} MiB  |  {3:N0} C" -f `
            $Gpu.Utilization, $Gpu.MemoryUsed, $Gpu.MemoryTotal, $Gpu.Temperature)
    }
    if ($ErrorBytes -gt 0) {
        Write-Host ("[오류] stderr {0:N0} bytes - 로그 확인 필요" -f $ErrorBytes) -ForegroundColor Red
    }

    Write-Host ""
    if ($IsWarmup) {
        Write-Host "※ 워밍업 성공률은 정책 성능이 아니라 데이터 수집 기준선입니다." -ForegroundColor Yellow
    } else {
        Write-Host "※ 정책 성공률은 직접 RS 성공을 제외한 공식 승급 평가 표본 기준입니다." -ForegroundColor DarkGray
    }
    Write-Host "※ ETA는 최근 여러 로그 구간 평균이며, 500,000 step 이후 최종 승급 대기는 추가될 수 있습니다." -ForegroundColor DarkGray
    Write-Host "   이 창을 닫아도 학습은 계속됩니다. 5초마다 갱신합니다." -ForegroundColor DarkGray
}

do {
    Show-Dashboard
    if ($Once) {
        break
    }
    Start-Sleep -Seconds ([math]::Max(2, $RefreshSeconds))
} while ($true)
