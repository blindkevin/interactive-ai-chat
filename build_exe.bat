@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Prefer a venv inside the repository; keep the sibling venv layout as fallback.
set "PYTHON=%~dp0..\venv\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"
if exist "%~dp0venv\Scripts\python.exe" set "PYTHON=%~dp0venv\Scripts\python.exe"
set "BUILD=%~dp0_rebuild"
set "PYDIST=%BUILD%\main"
set "FINAL=%BUILD%\main.dist"
set "WORK=%BUILD%\pyinstaller"
set "SPEC=%BUILD%\main.spec"
set "MODELS=%~dp0models"
set "KEEP=%BUILD%\keep-data"

if not exist "%PYTHON%" (
    echo Python venv not found: %PYTHON%
    pause
    exit /b 1
)

"%PYTHON%" -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo PyInstaller is not installed in the chatbot venv.
    echo Run: "%PYTHON%" -m pip install pyinstaller
    pause
    exit /b 1
)

echo Preserving settings and conversations from the previous build...
if exist "%KEEP%" rmdir /s /q "%KEEP%"
if exist "%FINAL%" (
    mkdir "%KEEP%" >nul 2>&1
    if exist "%FINAL%\settings.ini" copy /y "%FINAL%\settings.ini" "%KEEP%\settings.ini" >nul
    if exist "%FINAL%\chatbot.sqlite3" copy /y "%FINAL%\chatbot.sqlite3" "%KEEP%\chatbot.sqlite3" >nul
    if exist "%FINAL%\chatbot.sqlite3-wal" copy /y "%FINAL%\chatbot.sqlite3-wal" "%KEEP%\chatbot.sqlite3-wal" >nul
    if exist "%FINAL%\chatbot.sqlite3-shm" copy /y "%FINAL%\chatbot.sqlite3-shm" "%KEEP%\chatbot.sqlite3-shm" >nul
    if exist "%FINAL%\attachments" xcopy "%FINAL%\attachments" "%KEEP%\attachments" /e /i /q /y >nul
)

if exist "%PYDIST%" rmdir /s /q "%PYDIST%"
if exist "%WORK%" rmdir /s /q "%WORK%"
if exist "%SPEC%" del /q "%SPEC%"

echo Building with PyInstaller...
"%PYTHON%" -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --onedir ^
  --windowed ^
  --name main ^
  --distpath "%BUILD%" ^
  --workpath "%WORK%" ^
  --specpath "%BUILD%" ^
  --add-data "%MODELS%;models" ^
  --collect-all ptts ^
  --collect-all _sounddevice_data ^
  main.py

if errorlevel 1 (
    echo.
    echo Build failed. The previous main.dist was left untouched.
    if exist "%PYDIST%" rmdir /s /q "%PYDIST%"
    if exist "%WORK%" rmdir /s /q "%WORK%"
    pause
    exit /b 1
)

if not exist "%PYDIST%\main.exe" (
    echo Build finished without main.exe. The previous main.dist was left untouched.
    pause
    exit /b 1
)

rem PyInstaller stores bundled data under _internal. The app looks for the
rem Phonon checkpoint beside main.exe, so move it to the distribution root.
if exist "%PYDIST%\_internal\models" move /y "%PYDIST%\_internal\models" "%PYDIST%\models" >nul

rem Mirror into main.dist instead of renaming the folder: a file watcher or
rem indexer may hold a handle on main.dist itself, which blocks rmdir/rename
rem but not replacing its contents. /MIR also removes stale files.
if not exist "%FINAL%" mkdir "%FINAL%" >nul 2>&1
robocopy "%PYDIST%" "%FINAL%" /MIR /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (
    echo.
    echo Failed to update _rebuild\main.dist. The previous contents were kept.
    pause
    exit /b 1
)
if exist "%PYDIST%" rmdir /s /q "%PYDIST%"

rem Keep the previous settings/database (including WAL files and attachments),
rem or seed a fresh build from the source copies.
if exist "%KEEP%\settings.ini" (
    copy /y "%KEEP%\settings.ini" "%FINAL%\settings.ini" >nul
) else (
    copy /y "settings.ini" "%FINAL%\settings.ini" >nul
)
if exist "%KEEP%\chatbot.sqlite3" (
    copy /y "%KEEP%\chatbot.sqlite3" "%FINAL%\chatbot.sqlite3" >nul
) else (
    copy /y "chatbot.sqlite3" "%FINAL%\chatbot.sqlite3" >nul
)
if exist "%KEEP%\chatbot.sqlite3-wal" copy /y "%KEEP%\chatbot.sqlite3-wal" "%FINAL%\chatbot.sqlite3-wal" >nul
if exist "%KEEP%\chatbot.sqlite3-shm" copy /y "%KEEP%\chatbot.sqlite3-shm" "%FINAL%\chatbot.sqlite3-shm" >nul
if exist "%KEEP%\attachments" xcopy "%KEEP%\attachments" "%FINAL%\attachments" /e /i /q /y >nul
if exist "%KEEP%" rmdir /s /q "%KEEP%"

echo.
echo Build finished in _rebuild\main.dist.
echo Settings, conversations and attachments from the previous build were kept.
pause
