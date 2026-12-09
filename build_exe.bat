@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Usage:
rem   build_exe.bat          Local build in _rebuild\main.dist. Settings,
rem                          database and attachments from the previous build
rem                          are preserved on purpose.
rem   build_exe.bat release  Clean package in _rebuild\release, without any
rem                          personal data, plus a ready-to-publish zip.
set "RELEASE="
if /i "%~1"=="release" set "RELEASE=1"

rem CI can provide the interpreter through CHATBOT_PYTHON.
if defined CHATBOT_PYTHON (
    set "PYTHON=%CHATBOT_PYTHON%"
    goto :python_ready
)
set "PYTHON=%~dp0..\venv\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"
if exist "%~dp0venv\Scripts\python.exe" set "PYTHON=%~dp0venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Python venv not found: %PYTHON%
    echo Create one with: py -3.13 -m venv .venv
    echo Then install: .venv\Scripts\python.exe -m pip install -r requirements-dev.txt
    pause
    exit /b 1
)
:python_ready

set "BUILD=%~dp0_rebuild"
set "PYDIST=%BUILD%\main"
set "WORK=%BUILD%\pyinstaller"
set "SPEC=%BUILD%\main.spec"
set "MODELS=%~dp0models"
set "KEEP=%BUILD%\keep-data"
set "RELROOT=%BUILD%\release"
set "ZIP=%RELROOT%\InteractiveAIChat-win64.zip"
if defined RELEASE (
    set "FINAL=%RELROOT%\main.dist"
) else (
    set "FINAL=%BUILD%\main.dist"
)

"%PYTHON%" -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo PyInstaller is not installed for %PYTHON%
    echo Run: "%PYTHON%" -m pip install -r requirements-dev.txt
    if not defined RELEASE pause
    exit /b 1
)

if not exist "%MODELS%\phonon-40m-multilingual-q8\model.q8.gguf" (
    echo Speech model not found in "%MODELS%\phonon-40m-multilingual-q8"
    echo Run: "%PYTHON%" tools\download_models.py
    if not defined RELEASE pause
    exit /b 1
)

if defined RELEASE goto :skip_keep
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
:skip_keep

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
    if not defined RELEASE pause
    exit /b 1
)

if not exist "%PYDIST%\main.exe" (
    echo Build finished without main.exe. The previous main.dist was left untouched.
    if not defined RELEASE pause
    exit /b 1
)

rem PyInstaller stores bundled data under _internal. The app looks for the
rem Phonon checkpoint beside main.exe, so move it to the distribution root.
if exist "%PYDIST%\_internal\models" move /y "%PYDIST%\_internal\models" "%PYDIST%\models" >nul

if defined RELEASE goto :package_release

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
    if exist "settings.ini" copy /y "settings.ini" "%FINAL%\settings.ini" >nul
)
if exist "%KEEP%\chatbot.sqlite3" (
    copy /y "%KEEP%\chatbot.sqlite3" "%FINAL%\chatbot.sqlite3" >nul
) else (
    if exist "chatbot.sqlite3" copy /y "chatbot.sqlite3" "%FINAL%\chatbot.sqlite3" >nul
)
if exist "%KEEP%\chatbot.sqlite3-wal" copy /y "%KEEP%\chatbot.sqlite3-wal" "%FINAL%\chatbot.sqlite3-wal" >nul
if exist "%KEEP%\chatbot.sqlite3-shm" copy /y "%KEEP%\chatbot.sqlite3-shm" "%FINAL%\chatbot.sqlite3-shm" >nul
if exist "%KEEP%\attachments" xcopy "%KEEP%\attachments" "%FINAL%\attachments" /e /i /q /y >nul
if exist "%KEEP%" rmdir /s /q "%KEEP%"

echo.
echo Build finished in _rebuild\main.dist.
echo Settings, conversations and attachments from the previous build were kept.
pause
exit /b 0

:package_release
rem Release package: never include settings.ini, database, attachments or logs.
if not exist "%RELROOT%" mkdir "%RELROOT%" >nul 2>&1
if not exist "%FINAL%" mkdir "%FINAL%" >nul 2>&1
robocopy "%PYDIST%" "%FINAL%" /MIR /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (
    echo.
    echo Failed to update _rebuild\release\main.dist.
    exit /b 1
)
if exist "%PYDIST%" rmdir /s /q "%PYDIST%"

del /q "%FINAL%\settings.ini" >nul 2>&1
del /q "%FINAL%\chatbot.sqlite3" >nul 2>&1
del /q "%FINAL%\chatbot.sqlite3-wal" >nul 2>&1
del /q "%FINAL%\chatbot.sqlite3-shm" >nul 2>&1
del /q "%FINAL%\chatbot.log" >nul 2>&1
if exist "%FINAL%\attachments" rmdir /s /q "%FINAL%\attachments"

copy /y "LICENSE" "%FINAL%\LICENSE" >nul
copy /y "THIRD_PARTY_NOTICES.md" "%FINAL%\THIRD_PARTY_NOTICES.md" >nul

if exist "%ZIP%" del /q "%ZIP%"
echo Compressing release package...
"%PYTHON%" "%~dp0tools\package_release.py" "%FINAL%" "%ZIP%"
if errorlevel 1 (
    echo Failed to create "%ZIP%".
    exit /b 1
)

echo.
for %%F in ("%ZIP%") do echo Release package: %%~fF [%%~zF bytes]
echo No settings.ini, database, attachments or logs were included.
exit /b 0
