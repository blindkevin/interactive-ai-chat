@echo off
setlocal
rem Executa o downloader usando a venv do repositório quando ela existir.
set "PYTHON="
if exist "%~dp0..\.venv\Scripts\python.exe" set "PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not defined PYTHON if exist "%~dp0..\venv\Scripts\python.exe" set "PYTHON=%~dp0..\venv\Scripts\python.exe"
if not defined PYTHON if exist "%~dp0..\..\venv\Scripts\python.exe" set "PYTHON=%~dp0..\..\venv\Scripts\python.exe"
if not defined PYTHON set "PYTHON=python"

"%PYTHON%" "%~dp0download_models.py" %*
if errorlevel 1 (
    echo.
    echo O download nao foi concluido. Leia a mensagem acima.
    pause
)
