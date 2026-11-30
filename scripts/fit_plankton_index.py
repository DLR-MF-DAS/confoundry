"""Run with: uv run --extra kan python scripts/fit_plankton_index.py"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from confoundry.plankton_index import main

if __name__ == '__main__':
    main()
