@echo off
setlocal
powershell -ExecutionPolicy Bypass -File "%~dp0build_windows.ps1"
if errorlevel 1 (
  echo Windows 打包失败
  exit /b 1
)
echo Windows 版本已生成到 dist
