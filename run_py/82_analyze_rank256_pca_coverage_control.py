"""Verify frozen coverage evidence and the new PCA-removal contrast."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

if __name__ == "__main__":
    from mfgh_gda.lore_coverage_analysis import main
    main()
