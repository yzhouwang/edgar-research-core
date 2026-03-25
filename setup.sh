#!/usr/bin/env bash
# setup.sh
# Bootstraps the EDGAR research skill environment

set -euo pipefail

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "Setting up OpenClaw EDGAR Skill in $SKILL_DIR..."

cd "$SKILL_DIR"

# Pick a supported Python version
if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="python3.12"
elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
else
    echo "Error: Python 3.12 or 3.11 is required."
    echo "Install one first, for example on macOS:"
    echo "  brew install python@3.12"
    exit 1
fi

echo "Using Python: $($PYTHON_BIN --version)"

# Recreate venv if missing
if [ ! -d "venv" ]; then
    echo "Creating isolated Python virtual environment..."
    "$PYTHON_BIN" -m venv venv
fi

source venv/bin/activate

# Safety check: fail fast if current venv is Python 3.13+
PY_VER=$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if python - <<'PY'
import sys
sys.exit(0 if sys.version_info < (3, 13) else 1)
PY
then
    :
else
    echo "Error: current virtualenv uses Python $PY_VER, which is unsupported for this project."
    echo "Delete it and rerun:"
    echo "  rm -rf venv && bash setup.sh"
    exit 1
fi

echo "Installing requirements..."
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip check

# Ensure data directories exist
mkdir -p data/filings data/parsed data/chroma_db

echo "Setup complete. To run the data ingestion pipeline, the agent should invoke:"
echo "  ./venv/bin/python edgar_setup.py --ticker <TICKER> --months 12"
echo "Then query with:"
echo "  ./venv/bin/python sec_research.py --mode filing --ticker <TICKER> --question \"<QUESTION>\" --json"
