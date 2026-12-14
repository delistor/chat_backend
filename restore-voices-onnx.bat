@echo off
cd /d "%~dp0"
copy /b "voices-v1.1-zh.onnx.part1" + "voices-v1.1-zh.onnx.part2" + "voices-v1.1-zh.onnx.part3" "voices-v1.1-zh.onnx" >nul
if errorlevel 1 (
  echo Restore failed.
  exit /b 1
)
echo Restored: voices-v1.1-zh.onnx
certutil -hashfile "voices-v1.1-zh.onnx" SHA256
pause
