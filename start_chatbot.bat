@echo off
setlocal
rem Prefer o venv dentro do repositorio; aceita o venv irmao usado no projeto original.
set "PYTHON="
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not defined PYTHON if exist "%~dp0venv\Scripts\python.exe" set "PYTHON=%~dp0venv\Scripts\python.exe"
if not defined PYTHON if exist "%~dp0..\venv\Scripts\python.exe" set "PYTHON=%~dp0..\venv\Scripts\python.exe"

if not defined PYTHON (
    echo Python virtual environment not found.
    echo Create one with: py -3.13 -m venv .venv
    echo Then install the dependencies: .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

"%PYTHON%" "%~dp0main.py" %*
if errorlevel 1 (
    echo.
    echo Interactive AI Chat exited with an error.
    pause
)
