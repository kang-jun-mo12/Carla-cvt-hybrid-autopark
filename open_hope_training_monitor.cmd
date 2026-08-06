@echo off
setlocal
chcp 65001 >nul
set "REPO=%~dp0"
title HOPE-CARLA v4 Success and Loss Dashboard
color 0B
echo ================================================================================
echo  HOPE-CARLA ENHANCED v4 - SUCCESS + LOSS DASHBOARD
echo  Closing this window does not stop training.
echo ================================================================================
echo.
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%REPO%scripts\hope_town05\monitor_training.ps1" -RunDir "%REPO%logs\hope_procedural_carla_enhanced_seed42_rsfix_v4" -RefreshSeconds 5
endlocal
