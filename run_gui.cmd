@echo off
echo ========================================
echo   Vocabulary Trimmer - Interface GUI
echo ========================================
echo.

cd /d "%~dp0"
python vocab_runner.py --gui
pause
