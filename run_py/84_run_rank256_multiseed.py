"""Run fixed final-model seed stability. CPU; user launches training."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

if __name__ == "__main__":
    from mfgh_gda.rank256_multiseed import main
    main()
