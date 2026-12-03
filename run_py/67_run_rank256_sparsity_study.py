"""Association sparsity with frozen official test queries and candidate pools."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    from mfgh_gda.evidence_study_runner import main
    main("sparsity", Path(__file__))
