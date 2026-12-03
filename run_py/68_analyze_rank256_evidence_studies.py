"""Verify complete study artifacts, export all metrics and paired intervals."""
import argparse
from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, nargs="+", help="One or both study directories")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/analysis/rank256_evidence_studies")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261028)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.bootstrap < 100 or args.threads < 1 or args.bootstrap_seed < 0:
        parser.error("invalid bootstrap or thread parameters")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    from threadpoolctl import threadpool_limits
    from mfgh_gda.evidence_study_analysis import analyze
    from mfgh_gda.sirer_parameter_sensitivity import read_json, atomic_json, exclusive_run_lock
    directories = args.input_dir or [ROOT / f"results/rank256_{study}_study" for study in ("semantic", "sparsity")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_run_lock(args.output_dir), threadpool_limits(limits=args.threads):
        inspected = {}
        for directory in directories:
            directory = directory if directory.is_absolute() else ROOT / directory
            study = read_json(directory / "manifest.json")["contract"]["study"]
            path = analyze(directory, args.output_dir / study, args.bootstrap, args.bootstrap_seed)
            inspected[study] = directory
            print(f"verified_report={path}", flush=True)
        if set(inspected) == {"semantic", "sparsity"}:
            manifests = {s: read_json(p / "manifest.json")["contract"] for s, p in inspected.items()}
            left, right = manifests["semantic"], manifests["sparsity"]
            same_protocol = all(left[k] == right[k] for k in ("seed", "threads", "anchor_params", "matrix_rank", "hypergraph_rank", "smoke"))
            same_inputs = left["fingerprints"]["input_sha256"] == right["fingerprints"]["input_sha256"]
            same_runtime = left["fingerprints"]["runtime_versions"] == right["fingerprints"]["runtime_versions"]
            comparison = {"same_protocol": same_protocol, "same_inputs": same_inputs, "same_runtime": same_runtime, "folds": []}
            for fold in range(1, 11):
                a, b = (read_json(inspected[s] / f"fold_{fold:02d}" / "retain_100/result.json") for s in ("semantic", "sparsity"))
                same_training = a["training"]["inputs"]["array_hashes"] == b["training"]["inputs"]["array_hashes"]
                difference = max(abs(value - b["settings"]["full"][section][metric])
                                 for section, metrics in a["settings"]["full"].items() for metric, value in metrics.items())
                comparison["folds"].append({"fold": fold, "same_training_arrays": same_training, "full_model_max_metric_difference": difference})
                if same_protocol and same_inputs and same_runtime and (not same_training or difference > 1e-12):
                    raise ValueError("Studies with identical baseline contracts disagree at retention 100%; review before combining")
            atomic_json(args.output_dir / "cross_study_anchor_audit.json", comparison)


if __name__ == "__main__":
    main()
