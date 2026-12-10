@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 > nul
title ANPR - NVR - Автоматичне встановлення

set "WORK_DIR=%~dp0TMP"
set "REPO_ZIP=%WORK_DIR%\anpr_repo_main.zip"
set "REPO_EXT=%WORK_DIR%\_extract"
set "REPO_URL=https://github.com/OlegSkalGit/Get-plate-number-from-camera/archive/refs/heads/main.zip"
set "SELF_URL=https://raw.githubusercontent.com/OlegSkalGit/Get-plate-number-from-camera/main/0_INSTALL.bat"
set "SELF_TMP=%WORK_DIR%\0_INSTALL.bat"

if /i not "%~1"=="--no-self-update" (
    if not exist "%WORK_DIR%" mkdir "%WORK_DIR%"
    echo Перевірка оновлення 0_INSTALL.bat...
    set "ANPR_SELF_PATH=%~f0"
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
      "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; " ^
      "try { " ^
      "  $u = $env:SELF_URL + '?t=' + [DateTimeOffset]::UtcNow.ToUnixTimeSeconds(); " ^
      "  $wc = New-Object System.Net.WebClient; " ^
      "  $bytes = $wc.DownloadData($u); " ^
      "  $txt = [Text.Encoding]::UTF8.GetString($bytes); " ^
      "  if ($txt -match '@echo off') { " ^
      "    $norm = ($txt -replace \"`r`n\", \"`n\") -replace \"`n\", \"`r`n\"; " ^
      "    [IO.File]::WriteAllText($env:SELF_TMP, $norm, (New-Object System.Text.UTF8Encoding($false))); " ^
      "    $h1 = (Get-FileHash -LiteralPath $env:ANPR_SELF_PATH -Algorithm SHA256).Hash; " ^
      "    $h2 = (Get-FileHash -LiteralPath $env:SELF_TMP -Algorithm SHA256).Hash; " ^
      "    if ($h1 -ne $h2) { exit 42 } " ^
      "  } " ^
      "} catch { exit 0 }; exit 0"
    if !errorlevel!==42 (
        echo Знайдено нову версію 0_INSTALL.bat! Оновлення та перезапуск...
        (copy /Y "%SELF_TMP%" "%~f0" > nul) && ("%~f0" --no-self-update & exit /b 0)
    )
)

if exist "%~dp0ANPR_Monitor\ANPR_Monitor.exe" (
    echo.
    echo Увага: папка ANPR_Monitor вже існує.
    echo Налаштування ^(config.json^) та локальний архів буде збережено автоматично.
    choice /C YN /N /M "Оновити ANPR_Monitor до останньої версії? [Y - Так / N - Відхилити]: "
    if errorlevel 2 (
        echo Завантаження скасовано користувачем.
        exit /b 0
    )
)

if exist "%WORK_DIR%" rmdir /s /q "%WORK_DIR%"
mkdir "%WORK_DIR%"

echo ========================================================
echo   Завантаження проєкту з GitHub у TMP...
echo ========================================================
where curl.exe >nul 2>&1
if %errorlevel%==0 (
    curl.exe -fL "%REPO_URL%" -o "%REPO_ZIP%"
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri $env:REPO_URL -OutFile $env:REPO_ZIP"
)
if errorlevel 1 (
    echo [ПОМИЛКА] Не вдалося завантажити репозиторій з GitHub.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo   Розпакування файлів у TMP...
echo ========================================================
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Expand-Archive -LiteralPath $env:REPO_ZIP -DestinationPath $env:REPO_EXT -Force"
if errorlevel 1 (
    echo [ПОМИЛКА] Не вдалося розпакувати архів.
    pause
    exit /b 1
)

robocopy "%REPO_EXT%\Get-plate-number-from-camera-main" "%WORK_DIR%" /E /MOVE /IS /IT > nul
if errorlevel 8 (
    echo [ПОМИЛКА] Помилка копіювання файлів проєкту.
    pause
    exit /b 1
)

if exist "%REPO_ZIP%" del /f /q "%REPO_ZIP%"
if exist "%REPO_EXT%" rmdir /s /q "%REPO_EXT%"

if not exist "%WORK_DIR%\1_SETUP.bat" (
    echo [ПОМИЛКА] Файл 1_SETUP.bat не знайдено після розпакування.
    pause
    exit /b 1
)

cd /d "%WORK_DIR%"

echo.
echo ========================================================
echo   Запуск 1_SETUP.bat...
echo ========================================================
call "%WORK_DIR%\1_SETUP.bat"
if not exist "%WORK_DIR%\.venv\Scripts\python.exe" (
    echo [ПОМИЛКА] 1_SETUP.bat не створив віртуальне оточення .venv.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo   Завантаження моделей для модулів...
echo ========================================================
if not exist "%WORK_DIR%\models" mkdir "%WORK_DIR%\models"
for %%M in (best.onnx cct_xs_v2_global.onnx cct_xs_v2_global_plate_config.yaml scrfd_face_detector.onnx face_recognizer.onnx yolo11n.onnx) do (
    set "NEED_DL=0"
    if not exist "%WORK_DIR%\models\%%M" (
        set "NEED_DL=1"
    ) else (
        for %%A in ("%WORK_DIR%\models\%%M") do if %%~zA LSS 512 set "NEED_DL=1"
    )
    if "!NEED_DL!"=="1" (
        echo Завантаження %%M...
        where curl.exe >nul 2>&1
        if !errorlevel!==0 (
            curl.exe -fL "https://media.githubusercontent.com/media/OlegSkalGit/Get-plate-number-from-camera/main/models/%%M" -o "%WORK_DIR%\models\%%M"
        ) else (
            set "ANPR_MODEL_URL=https://media.githubusercontent.com/media/OlegSkalGit/Get-plate-number-from-camera/main/models/%%M"
            set "ANPR_MODEL_OUT=%WORK_DIR%\models\%%M"
            powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri $env:ANPR_MODEL_URL -OutFile $env:ANPR_MODEL_OUT"
        )
    )
)
"%WORK_DIR%\.venv\Scripts\python.exe" -c "from scripts.core.module_registry import ModuleRegistry; r = ModuleRegistry('.'); [print(e['id'], '->', e['spec']['ensure_resources']('.', download=True).get('message', 'OK')) for e in r.list_modules() if callable(e['spec'].get('ensure_resources'))]"

if not exist "%WORK_DIR%\4_BUILD_exe.bat" (
    echo [ПОМИЛКА] Файл 4_BUILD_exe.bat не знайдено.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo   Збірка EXE (4_BUILD_exe.bat)...
echo ========================================================
call "%WORK_DIR%\4_BUILD_exe.bat"
if not exist "%WORK_DIR%\dist\ANPR_Monitor\ANPR_Monitor.exe" (
    echo [ПОМИЛКА] Збірка ANPR_Monitor не знайдена у TMP\dist\ANPR_Monitor.
    pause
    exit /b 1
)

cd /d "%~dp0"

echo.
echo ========================================================
echo   Перенесення ANPR_Monitor ^(зі збереженням даних^) та очищення TMP...
echo ========================================================
set "BACKUP_DIR=%~dp0_ANPR_UserDataBackup"
if exist "%BACKUP_DIR%" rmdir /s /q "%BACKUP_DIR%"
if exist "%~dp0ANPR_Monitor" (
    mkdir "%BACKUP_DIR%"
    if exist "%~dp0ANPR_Monitor\config.json" copy /Y "%~dp0ANPR_Monitor\config.json" "%BACKUP_DIR%\config.json" > nul
    for %%D in (archive cameras faces_db plates_db cuda ort_backends) do (
        if exist "%~dp0ANPR_Monitor\%%D" (
            move "%~dp0ANPR_Monitor\%%D" "%BACKUP_DIR%\%%D" > nul 2>&1
            if errorlevel 1 robocopy "%~dp0ANPR_Monitor\%%D" "%BACKUP_DIR%\%%D" /E /MOVE > nul
        )
    )
    rmdir /s /q "%~dp0ANPR_Monitor"
)
move "%WORK_DIR%\dist\ANPR_Monitor" "%~dp0ANPR_Monitor" > nul
if errorlevel 1 (
    robocopy "%WORK_DIR%\dist\ANPR_Monitor" "%~dp0ANPR_Monitor" /E /MOVE > nul
)
if exist "%BACKUP_DIR%" (
    if exist "%BACKUP_DIR%\config.json" copy /Y "%BACKUP_DIR%\config.json" "%~dp0ANPR_Monitor\config.json" > nul
    for %%D in (archive cameras faces_db plates_db cuda ort_backends) do (
        if exist "%BACKUP_DIR%\%%D" (
            if not exist "%~dp0ANPR_Monitor\%%D" (
                move "%BACKUP_DIR%\%%D" "%~dp0ANPR_Monitor\%%D" > nul 2>&1
                if errorlevel 1 robocopy "%BACKUP_DIR%\%%D" "%~dp0ANPR_Monitor\%%D" /E /MOVE > nul
            ) else (
                robocopy "%BACKUP_DIR%\%%D" "%~dp0ANPR_Monitor\%%D" /E /MOVE > nul
            )
        )
    )
    rmdir /s /q "%BACKUP_DIR%"
)

if exist "%WORK_DIR%\0_INSTALL.bat" copy /Y "%WORK_DIR%\0_INSTALL.bat" "%~dp00_INSTALL.bat" > nul
if exist "%WORK_DIR%" rmdir /s /q "%WORK_DIR%"

echo.
echo ========================================================
echo   Готово! Програма знаходиться у папці ANPR_Monitor
echo ========================================================
pause
