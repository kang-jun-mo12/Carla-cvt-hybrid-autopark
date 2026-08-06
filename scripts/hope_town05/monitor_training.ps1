[CmdletBinding()]
param(
    [string] $RunDir = "logs\hope_procedural_tesla_paper_seed42",
    [int] $RefreshSeconds = 5,
    [int] $MaximumEpisodes = 100000,
    [switch] $Once
)

$ErrorActionPreference = "SilentlyContinue"
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = [Console]::OutputEncoding
$RepoRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
if (-not [IO.Path]::IsPathRooted($RunDir)) { $RunDir = Join-Path $RepoRoot $RunDir }
$LogPath = Join-Path $RunDir "training.jsonl"
$Host.UI.RawUI.WindowTitle = "HOPE Paper SAC + Tesla - Training Dashboard"

function Success-Rate([object[]] $Rows) {
    if ($Rows.Count -eq 0) { return "-" }
    $Success = @($Rows | Where-Object { $_.success -eq $true }).Count
    return ("{0,5:N1}% ({1}/{2})" -f (100.0 * $Success / $Rows.Count), $Success, $Rows.Count)
}

function Duration-Text([double] $Seconds) {
    if ([double]::IsNaN($Seconds) -or [double]::IsInfinity($Seconds)) { return "-" }
    $Span = [TimeSpan]::FromSeconds([math]::Max(0.0, $Seconds))
    if ($Span.Days -gt 0) { return ("{0}d {1:00}:{2:00}" -f $Span.Days, $Span.Hours, $Span.Minutes) }
    return ("{0:00}:{1:00}" -f [int]$Span.TotalHours, $Span.Minutes)
}

while ($true) {
    Clear-Host
    Write-Host "================================================================================" -ForegroundColor Cyan
    Write-Host " HOPE PAPER SAC + TESLA SPEC  |  SUCCESS + LOSS" -ForegroundColor Cyan
    Write-Host (" {0:yyyy-MM-dd HH:mm:ss}" -f (Get-Date)) -ForegroundColor DarkGray
    Write-Host "================================================================================" -ForegroundColor Cyan

    if (-not (Test-Path -LiteralPath $LogPath)) {
        Write-Host "`nWaiting for training log: $LogPath" -ForegroundColor Yellow
        if ($Once) { break }
        Start-Sleep -Seconds $RefreshSeconds
        continue
    }

    $Rows = @()
    Get-Content -LiteralPath $LogPath -Tail 2500 | ForEach-Object {
        try { $Rows += ($_ | ConvertFrom-Json) } catch {}
    }
    $Episodes = @($Rows | Where-Object { $_.type -eq "episode" })
    $Dashboards = @($Rows | Where-Object { $_.type -eq "dashboard" })
    if ($Dashboards.Count -eq 0) {
        Write-Host "`nWaiting for the first dashboard record." -ForegroundColor Yellow
        if ($Once) { break }
        Start-Sleep -Seconds $RefreshSeconds
        continue
    }

    $Last = $Dashboards[-1]
    $Recent20 = @($Episodes | Select-Object -Last 20)
    $Recent100 = @($Episodes | Select-Object -Last 100)
    $Prior100 = @()
    if ($Episodes.Count -gt 100) {
        $PriorStart = [math]::Max(0, $Episodes.Count - 200)
        $PriorCount = [math]::Min(100, $Episodes.Count - 100)
        $Prior100 = @($Episodes | Select-Object -Skip $PriorStart -First $PriorCount)
    }

    $EpisodeNumber = if ($Episodes.Count -gt 0) { [int]$Episodes[-1].episode } else { [int]$Last.episode }
    $Step = if ($Episodes.Count -gt 0) {
        [math]::Max([int]$Last.step, [int]$Episodes[-1].step)
    } else { [int]$Last.step }
    Write-Host "`n[PROGRESS]" -ForegroundColor White
    Write-Host (" Episode    {0,8:N0} / {1:N0} ({2,5:N2}%)" -f $EpisodeNumber, $MaximumEpisodes, (100.0 * $EpisodeNumber / $MaximumEpisodes))
    Write-Host (" Transition {0,8:N0}  |  Replay {1,8:N0}" -f $Step, [int]$Last.replay_size)
    $Phase = if ($Step -lt 10240) { "RANDOM WARMUP" } else { "SAC POLICY LEARNING" }
    Write-Host (" Phase      {0}" -f $Phase) -ForegroundColor Yellow

    Write-Host "`n[SUCCESS RATE]" -ForegroundColor White
    Write-Host (" Last  20 episodes  {0}" -f (Success-Rate $Recent20))
    Write-Host (" Last 100 episodes  {0}" -f (Success-Rate $Recent100))
    Write-Host (" Prior 100 episodes {0}" -f (Success-Rate $Prior100))
    foreach ($Family in @("procedural_normal", "procedural_complex", "procedural_extreme")) {
        $FamilyRows = @($Recent100 | Where-Object { $_.family -eq $Family })
        Write-Host ("  - {0,-20} {1}" -f $Family, (Success-Rate $FamilyRows))
    }

    Write-Host "`n[TRAINING LOSS]" -ForegroundColor White
    if ($null -ne $Last.critic_loss) {
        Write-Host (" Critic loss       {0,10:N6}" -f [double]$Last.critic_loss)
        Write-Host (" Actor loss        {0,10:N6}" -f [double]$Last.actor_loss)
        Write-Host (" Intervention loss {0,10:N6}" -f [double]$Last.historical_intervention_loss)
        Write-Host (" Alpha             {0,10:N6}" -f [double]$Last.alpha)
        Write-Host (" TD abs error      {0,10:N6}" -f [double]$Last.td_abs)
    } else {
        Write-Host " No optimizer loss yet: replay warmup is active." -ForegroundColor Yellow
    }

    Write-Host "`n[SPEED]" -ForegroundColor White
    Write-Host (" {0:N2} transition/s  |  ETA {1}" -f [double]$Last.steps_per_second, (Duration-Text ([double]$Last.eta_seconds)))
    if ($Episodes.Count -gt 0) {
        $LatestEpisode = $Episodes[-1]
        $Result = if ($LatestEpisode.success) { "SUCCESS" } else { if ($LatestEpisode.collision) { "COLLISION" } elseif ($LatestEpisode.timeout) { "TIMEOUT" } else { "FAILURE" } }
        Write-Host ("`nLatest episode: {0} | {1} | decision {2} | source {3}" -f $LatestEpisode.family, $Result, $LatestEpisode.decision, $LatestEpisode.action_source_at_terminal) -ForegroundColor DarkGray
    }
    Write-Host "`nAuto-refresh: 5 seconds. Closing this window does not stop training." -ForegroundColor DarkGray
    if ($Once) { break }
    Start-Sleep -Seconds $RefreshSeconds
}
