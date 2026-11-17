#!/usr/bin/env bash
set -euo pipefail

echo "=== Carry the Couch Together: Environment Setup ==="
VENV_DIR=".venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in $VENV_DIR using python3..."
    python3 -m venv "$VENV_DIR"
fi

echo "Activating virtual environment..."
source "$VENV_DIR/bin/activate"

echo "Upgrading base packaging tools..."
pip install --upgrade pip setuptools wheel

echo "Installing pinned dependencies from requirements.txt..."
pip install -r requirements.txt

echo "Verifying installation..."
python3 -c "
import sys
print(f'Python version: {sys.version}')
for pkg in ['torch', 'vmas', 'gymnasium', 'pydantic', 'pytest']:
    try:
        mod = __import__(pkg)
        print(f'  {pkg}: {getattr(mod, \"__version__\", \"installed\")}')
    except ImportError as e:
        print(f'  {pkg}: NOT installed ({e})')
"

echo "=== Environment Setup Complete ==="
