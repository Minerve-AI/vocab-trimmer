@echo off
echo ========================================
echo   Vocabulary Trimmer - Desinstallation
echo ========================================
echo.

REM Se mettre dans le dossier du script
cd /d "%~dp0"

echo [1/2] Suppression des dependances...
pip uninstall -y -r requirements.txt

echo.
echo [2/2] Verification...
python -c "import torch" 2>nul
if errorlevel 1 (
    echo   torch n'est plus presente.
) else (
    echo   [ATTENTION] torch est toujours present.
)
echo.
echo ========================================
echo   Desinstallation terminee.
echo ========================================
pause
