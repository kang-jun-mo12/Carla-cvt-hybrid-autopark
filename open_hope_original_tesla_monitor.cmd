@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "RUN_NAME=%~1"
if "%RUN_NAME%"=="" set "RUN_NAME=hope_original_pygame_tesla_20m_fast_v2_seed42"
powershell.exe -NoExit -ExecutionPolicy Bypass -File "%~dp0scripts\monitor_hope_original_tesla.ps1" -RunName "%RUN_NAME%"
