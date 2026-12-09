"""SLAR_GD predict command."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).resolve().parent / "run_py/59_export_rank256_sirer.py"), *sys.argv[1:]]))
