"""Prepare condition-confirmed external labels, then evaluate frozen rankings. CPU only."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import argparse
    from mfgh_gda.rank256_external_rcv import prepare_rcv, evaluate_rcv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "evaluate"), default="all")
    parser.add_argument("--ranking-dir", type=Path, default=ROOT / "results/rank256_final_unknown_rankings")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed/hergepred")
    parser.add_argument("--original-prepared-dir", type=Path, default=ROOT / "data/validation/rank256_external_clinvar")
    parser.add_argument("--table", type=Path, default=ROOT / "data/external/rank256_validation/variant_summary.txt.gz")
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "data/validation/rank256_external_clinvar_rcv_v2")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/rank256_external_clinvar_rcv_v2")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--bootstrap-repeats", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 200 or args.bootstrap_repeats < 2:
        parser.error("Require batch-size 1..200 and bootstrap-repeats >=2")
    try:
        if args.stage in {"all", "prepare"}:
            prepare_rcv(ranking_dir=args.ranking_dir, processed_dir=args.processed_dir,
                        original_prepared_dir=args.original_prepared_dir, table_path=args.table,
                        output_dir=args.prepared_dir, batch_size=args.batch_size, offline=args.offline)
        if args.stage in {"all", "evaluate"}:
            evaluate_rcv(ranking_dir=args.ranking_dir, processed_dir=args.processed_dir,
                         prepared_dir=args.prepared_dir, output_dir=args.output_dir,
                         repeats=args.bootstrap_repeats, seed=args.seed)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"RCV external validation failed: {error}\n")


if __name__ == "__main__":
    main()
