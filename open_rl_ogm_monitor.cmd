@echo off
setlocal
set "REPO=%~dp0"
title RL-OGM Training Monitor
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%REPO%scripts\monitor_rl_ogm_training.ps1" -RunDir "%REPO%checkpoints\rl_ogm_route_teacher_v8r2_seed42" -TotalSteps 500000 -RefreshSeconds 5
endlocal
