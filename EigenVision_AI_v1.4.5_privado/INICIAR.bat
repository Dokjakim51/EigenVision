@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creando entorno virtual...
    python -m venv .venv
    if errorlevel 1 goto error
)
".venv\Scripts\python.exe" -c "import numpy, PIL, matplotlib, sklearn, cv2, tkinter" >nul 2>&1
if errorlevel 1 (
    echo Instalando bibliotecas...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto error
)
".venv\Scripts\python.exe" preparar_datos.py
if errorlevel 1 goto error
".venv\Scripts\python.exe" main.py
if errorlevel 1 goto error
exit /b 0
:error
echo.
echo No se pudo completar el inicio. Conserva el mensaje anterior para diagnosticarlo.
pause
exit /b 1
