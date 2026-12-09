"""SLAR_GD external command."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).resolve().parent / "run_py/run_external_model.py"), *sys.argv[1:]]))
