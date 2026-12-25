#!/usr/bin/env bash
set -e

echo "========================================"
echo "  Vocabulary Trimmer - Desinstallation"
echo "========================================"
echo

cd "$(dirname "$0")"

# shellcheck disable=SC1091
if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
fi

echo "[1/2] Suppression des dependances..."
pip uninstall -y -r requirements.txt

echo
echo "[2/2] Verification..."
if python -c "import torch" >/dev/null 2>&1; then
    echo "  [ATTENTION] torch est toujours presente."
else
    echo "  torch n'est plus presente."
fi

echo
echo "========================================"
echo "  Desinstallation terminee."
echo "  (supprimer le venv: rm -rf .venv)"
echo "========================================"
