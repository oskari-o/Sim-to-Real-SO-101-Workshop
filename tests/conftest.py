"""Pure-Python tests: no Isaac Sim. Run from the repo root with `pytest tests`."""
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source"))
