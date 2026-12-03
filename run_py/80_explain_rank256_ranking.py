"""Explain held-out positive score margins; reuse original 79 models/PCA."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "results/rank256_explainability")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--diseases-per-fold", type=int, default=100)
    parser.add_argument("--reference-size", type=int, default=16)
    parser.add_argument("--reference-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--existing-only", action="store_true", help="Correct/separate plots using saved 79 values only")
    parser.add_argument("--plots-only", action="store_true", help="Replot this 80 output, without model loading")
    args = parser.parse_args(argv)
    if args.smoke:
        args.folds, args.diseases_per_fold, args.reference_size = 1, 4, 4
    if (not 1 <= args.folds <= 10 or args.seed < 0
            or min(args.diseases_per_fold, args.reference_size, args.reference_repeats, args.k, args.threads, args.batch_size) < 1
            or sum((args.check_only, args.existing_only, args.plots_only)) > 1):
        parser.error("Require folds=1..10, positive sizes and at most one special execution mode")
    # Preserve the earlier failed-run manifests after the numerical-layout fix.
    args.output_dir = (args.output_dir or ROOT / ("results/smoke_rank256_rank_explanation_layoutfix" if args.smoke
                                               else "results/rank256_rank_explanation_layoutfix")).resolve()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    from mfgh_gda.rank256_explainability import atomic_json, digest, read_json, validate_output
    from mfgh_gda.rank256_rank_explanation_runtime import inspect_source, contract_for, run_folds
    from mfgh_gda.rank256_rank_explanation_plots import export_existing_context, summarize_and_plot
    from mfgh_gda.ndcg_supplement import run_lock
    from threadpoolctl import threadpool_limits
    try:
        validate_output(ROOT, args.output_dir, [args.source_dir])
        if args.plots_only:
            summarize_and_plot(args.output_dir)
            return
        context = inspect_source(ROOT, args)
        print(f"source79_uniform_rows={context['original_uniform_sample']['rows']} heldout_positives={context['original_uniform_sample']['heldout_positives']}", flush=True)
        if args.check_only:
            print("preflight_complete no_training no_prediction no_PCA_fit no_SHAP_execution no_output_written", flush=True)
            return
        contract = contract_for(ROOT, args, context)
        manifest = dict(contract=contract, contract_sha256=digest(contract))
        with run_lock(args.output_dir), threadpool_limits(limits=args.threads):
            path = args.output_dir / "manifest.json"
            if path.exists() and read_json(path) != manifest:
                raise ValueError("Keep existing 80 output and choose a new --output-dir after changing its configuration/code")
            if not path.exists():
                if any(p.name != ".ndcg.lock" for p in args.output_dir.iterdir()):
                    raise ValueError("Unrecognized nonempty output directory")
                atomic_json(path, manifest)
            export_existing_context(context, args.output_dir)
            if args.existing_only:
                print(f"saved_existing79_presentation={args.output_dir / 'supplement_existing79'}", flush=True)
                return
            import shap  # noqa: F401
            print("device=cpu study=heldout_positive_score_margins frozen_models_and_cached_PCA", flush=True)
            run_folds(ROOT, args, context, manifest["contract_sha256"])
            summarize_and_plot(args.output_dir)
        print(f"saved={args.output_dir / 'summary.json'}", flush=True)
    except (ValueError, FileNotFoundError, ImportError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
