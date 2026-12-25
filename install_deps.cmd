@echo off
echo ========================================
echo   Vocabulary Trimmer - Installation
echo ========================================
echo.

REM Se mettre dans le dossier du script
cd /d "%~dp0"

REM Vérifier Python
python --version 2>nul
if errorlevel 1 (
    echo [ERREUR] Python n'est pas trouve dans le PATH.
    echo Installez Python 3.12 depuis https://python.org et cochez "Add to PATH"
    pause
    exit /b 1
)

REM 1/3 Installer PyTorch avec CUDA
echo.
echo [1/3] Installation de PyTorch (version CUDA GPU)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

if errorlevel 1 (
    echo.
    echo [ERREUR] Installation de PyTorch echouee.
    echo Verifiez votre connection internet et relancez.
    echo.
    pause
    exit /b 1
)

REM 2/3 Installer les autres dependances
echo.
echo [2/3] Installation des autres dependances...
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo [ERREUR] pip a echoue. Essayez avec --only-binary pour regex:
    echo   pip install regex --only-binary=:all:
    echo.
)

REM 3/3 Verification
echo.
echo [3/3] Verification...
python -c "import torch; print('  PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "import transformers, sentencepiece, regex, safetensors; print('  Tous les modules sont importables.')"

echo.
echo ========================================
echo   Installation terminee avec succes !
echo ========================================
pause
