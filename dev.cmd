@echo off
rem TonicBridge on Windows. Run "dev" with no arguments to list the commands.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\dev.ps1" %*
