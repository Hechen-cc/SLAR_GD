"""SLAR_GD sensitivity command."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).resolve().parent / "run_py/58_run_rank256_sirer.py"), *sys.argv[1:]]))
