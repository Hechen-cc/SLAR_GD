"""SLAR_GD train command."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).resolve().parent / "run_py/61_run_rank256_layered_ablation.py"), *sys.argv[1:]]))
