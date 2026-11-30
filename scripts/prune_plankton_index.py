"""Prune an existing fitted index without retraining or requiring PyTorch."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from confoundry.plankton_pruning import main

if __name__ == '__main__':
    main()
