"""Explain frozen final HGB-LORE-GDA models; no classifier training."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "global", "cases"), default="all")
    parser.add_argument("--archive-dir", type=Path, default=ROOT / "results/rank256_layered_ablation_all")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "results/rank256_semantic_study")
    parser.add_argument("--case-archive", type=Path, default=ROOT / "results/rank256_final_unknown_rankings")
    parser.add_argument("--case-materials", type=Path, default=ROOT / "results/rank256_melgene_case_study")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--folds", type=int, default=10, help="First N official folds; supports extending 1 to 10")
    parser.add_argument("--diseases-per-fold", type=int, default=100)
    parser.add_argument("--candidates-per-disease", type=int, default=64)
    parser.add_argument("--statement-candidates-per-disease", type=int, default=16)
    parser.add_argument("--case-top-k", type=int, default=5)
    parser.add_argument("--comparison-rank", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261103, help="Attribution sampling seed; never changes model weights")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--smoke", action="store_true", help="Original rank256 frozen model; 1 fold, 4 diseases, small sample")
    parser.add_argument("--check-only", action="store_true", help="Read-only hashes/metadata; no SHAP import, model loading or PCA fit")
    parser.add_argument("--plots-only", action="store_true", help="Replot saved attribution arrays; no original models or SHAP required")
    args = parser.parse_args(argv)
    if args.smoke:
        args.folds, args.diseases_per_fold, args.candidates_per_disease = 1, 4, 8
        args.statement_candidates_per_disease, args.case_top_k = 4, 3
    if (not 1 <= args.folds <= 10 or not 1 <= args.case_top_k <= 20
            or args.comparison_rank <= args.case_top_k or args.seed < 0
            or min(args.threads, args.batch_size, args.diseases_per_fold, args.candidates_per_disease) < 1
            or args.statement_candidates_per_disease < 0):
        parser.error("Require folds=1..10, Top-K=1..20, comparison-rank>Top-K and positive sample/batch/thread counts")
    if args.check_only and args.plots_only:
        parser.error("Choose --check-only or --plots-only")
    args.output_dir = (args.output_dir or ROOT / ("results/smoke_rank256_explainability" if args.smoke
                                                else "results/rank256_explainability")).resolve()
    return parser, args


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser, args = parse_args(argv)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    from mfgh_gda.rank256_explainability import VERSION, atomic_json, digest, read_json, validate_output
    from mfgh_gda.rank256_explainability_plots import make_figures
    from mfgh_gda.rank256_explainability_runtime import make_contract, preflight, run_cases, run_global
    try:
        validate_output(ROOT, args.output_dir, [args.archive_dir, args.reference_dir, args.case_archive, args.case_materials])
        if args.plots_only:
            make_figures(args.output_dir)
            return
        context = preflight(ROOT, args)
        if args.check_only:
            print("preflight_complete no_model_loading no_prediction no_PCA_fit no_output_written", flush=True)
            if context["runtime"]["shap"] is None:
                print("SHAP is not installed yet; install requirements/explainability.txt before the real run", flush=True)
            return
        try:
            import shap  # noqa: F401 -- fail before creating output if compiled dependencies are incompatible
        except ImportError as error:
            raise ImportError("Install requirements/explainability.txt in this interpreter; no PyTorch/GPU needed. " + str(error)) from error
        from threadpoolctl import threadpool_limits
        from mfgh_gda.ndcg_supplement import run_lock
        contract = make_contract(ROOT, args, context)
        contract_sha = digest(contract)
        with run_lock(args.output_dir), threadpool_limits(limits=args.threads):
            manifest_path = args.output_dir / "manifest.json"
            manifest = dict(version=VERSION, contract_sha256=contract_sha, contract=contract)
            if manifest_path.exists():
                if read_json(manifest_path) != manifest:
                    raise ValueError("Explanation configuration/inputs/code changed; keep existing results and choose a new --output-dir")
            elif any(p.name != ".ndcg.lock" for p in args.output_dir.iterdir()):
                raise ValueError("Unrecognized nonempty output directory; choose a new --output-dir")
            else:
                atomic_json(manifest_path, manifest)
            print(f"device=cpu mode={args.mode} folds={args.folds} frozen_model_only TreeSHAP_raw_log_odds", flush=True)
            if args.mode in ("all", "global"):
                previous = args.output_dir / "global/summary.json"
                if previous.exists() and read_json(previous)["folds_completed"] > args.folds:
                    raise ValueError("Do not reduce the requested fold count in an existing output directory")
                run_global(ROOT, args, context, contract_sha)
            if args.mode in ("all", "cases"):
                run_cases(ROOT, args, context, contract_sha)
            make_figures(args.output_dir)
        print(f"saved={args.output_dir / 'summary.json'}", flush=True)
    except (ValueError, FileNotFoundError, ImportError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
