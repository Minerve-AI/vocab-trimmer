#!/usr/bin/env bash
set -e

echo "========================================"
echo "  Vocabulary Trimmer - Installation"
echo "========================================"
echo

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERREUR] python3 introuvable."
    echo "Installez Python 3.12 (apt install python3 python3-venv) puis relancez."
    exit 1
fi

echo "Python: $(python3 --version)"

# 1/4 Verifier python3-tk (GUI Tkinter, paquet systeme)
if ! python3 -c "import tkinter" >/dev/null 2>&1; then
    echo
    echo "[ATTENTION] Tkinter (python3-tk) est absent - necessaire pour la GUI."
    echo "Installez-le:"
    echo "  sudo apt install python3-tk"
fi

# 2/4 Creer l'environnement virtuel (PEP 668: pip systeme bloque)
echo
echo "[2/4] Creation de l'environnement virtuel (.venv)..."
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

# 3/4 PyTorch CUDA + dependances
echo
echo "[3/4] Installation de PyTorch (CUDA GPU)..."
if ! pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121; then
    echo "[ERREUR] PyTorch (CUDA) echoue. Pour un CPU only, relancez sans --index-url."
    exit 1
fi

echo
echo "[4/4] Installation des autres dependances..."
pip install -r requirements.txt \
    || echo "pip a echoue. Essayez: pip install regex --only-binary=:all:"

# Verification
echo
echo "Verification..."
python -c "import torch; print('  PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "import transformers, sentencepiece, regex, safetensors; print('  Tous les modules sont importables.')"

echo
echo "========================================"
echo "  Installation terminee avec succes !"
echo "  Activez le venv:  source .venv/bin/activate"
echo "========================================"
