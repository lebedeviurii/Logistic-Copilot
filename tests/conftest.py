import sys
from pathlib import Path

# Notebooks import `transforms` from their own folder; tests do the same.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lakehouse"))
