@echo off
setlocal
title JARVIS v2 - Windows App Builder
cd /d "%~dp0"

echo.
echo  ==========================================
echo      J.A.R.V.I.S. v2 Windows App Builder
echo  ==========================================
echo.

set "PYTHON=C:\Users\arjun\AppData\Local\Programs\Python\Python312\python.exe"
if not exist "%PYTHON%" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python 3.12 was not found.
    pause
    exit /b 1
  )
  set "PYTHON=python"
)

echo [1/4] Using Python:
"%PYTHON%" --version
if errorlevel 1 goto failed

echo.
echo [2/4] Building JARVIS v2 as a portable Windows application...
if exist "dist\JARVIS" rmdir /s /q "dist\JARVIS"
if exist "build" rmdir /s /q "build"

"%PYTHON%" -m PyInstaller --noconfirm --clean --windowed --onedir --name JARVIS --icon assistant.ico --add-data "model;model" --collect-all faster_whisper --collect-all ctranslate2 --collect-all tokenizers --collect-all av --collect-all sounddevice --collect-all vosk --collect-all pystray --collect-all comtypes --collect-all pycaw --collect-all edge_tts assistant.py
if errorlevel 1 goto failed

echo.
echo [3/4] Copying editable configuration and model into app folder...
if exist "config.json" copy /y "config.json" "dist\JARVIS\config.json" >nul
if exist "assistant.ico" copy /y "assistant.ico" "dist\JARVIS\assistant.ico" >nul
if exist "model" (
  if not exist "dist\JARVIS\model" xcopy "model" "dist\JARVIS\model" /E /I /Y >nul
)

(
  echo @echo off
  echo cd /d "%%~dp0"
  echo start "" "JARVIS.exe"
) > "dist\JARVIS\Start JARVIS.bat"

echo.
echo [4/4] Creating ZIP package...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Compress-Archive -Path 'dist\JARVIS\*' -DestinationPath 'JARVIS_v2_Portable.zip' -Force"

echo.
echo  ==========================================
echo            BUILD COMPLETE!
echo  ==========================================
echo.
echo Your portable app is ready here:
echo   %CD%\dist\JARVIS\JARVIS.exe
echo.
echo ZIP archive created at:
echo   %CD%\JARVIS_v2_Portable.zip
echo.
exit /b 0

:failed
echo.
echo BUILD FAILED. Check the error above.
pause
exit /b 1
