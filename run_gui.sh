#!/usr/bin/env bash
set -e

echo "========================================"
echo "  Vocabulary Trimmer - Interface GUI"
echo "========================================"
echo

cd "$(dirname "$0")"

if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

python vocab_runner.py --gui
