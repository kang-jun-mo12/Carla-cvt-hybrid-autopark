@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_carla_python370.ps1" %*
exit /b %ERRORLEVEL%
