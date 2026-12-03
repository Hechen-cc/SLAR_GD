"""Layered rank256 ablation: seven information combinations and five deletions.

All existing ranking metrics, statement-subgroup metrics, and exact global
AUC/AUPR are computed. Historical experiment 58 and its archives are unchanged.
Default --experiment all fits 12 distinct branches per fold.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_CONTEXT = {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("combinations", "components", "all"), default="all")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lore-lookup", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/lore/sirer_statement_cache.npz")
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="Save evaluation sums after this many diseases")
    args = parser.parse_args(argv)
    if not 1 <= args.folds <= 10:
        parser.error("--folds must be 1..10")
    if min(args.threads, args.workers, args.checkpoint_every) < 1:
        parser.error("--threads, --workers and --checkpoint-every must be positive")
    if not 0 <= args.seed < 2**32 - 4000:
        parser.error("--seed is outside the supported range")
    if args.smoke:
        args.folds = 1
        args.workers = 1
    return args


def source_dependencies() -> tuple[Path, ...]:
    """Include the transitive local source imports used by this experiment."""
    package = ROOT / "src/mfgh_gda"
    pending = [
        "ablation_checkpoint", "data", "features", "splits", "experiments",
        "rank256_sirer", "rank256_layered_ablation", "rank256_global_scores", "ranking",
        "lore_features", "sirer_evidence_audit", "v5_features", "fusion",
    ]
    found = set()
    while pending:
        name = pending.pop()
        path = package / (name + ".py")
        if path in found or not path.is_file():
            continue
        found.add(path)
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                pending.append(node.module.split(".")[0])
    return tuple(sorted(found))


def init_worker(lookup_path: str, cache_path: str, threads: int):
    from threadpoolctl import threadpool_limits
    from mfgh_gda.data import load_processed
    from mfgh_gda.features import load_biological_views
    from mfgh_gda.lore_features import LoreProjector
    from mfgh_gda.sirer_evidence_audit import load_statement_cache
    from mfgh_gda.splits import load_hergepred_folds

    print(f"worker_pid={os.getpid()} loading_inputs threads={threads}", flush=True)
    with threadpool_limits(limits=threads):
        data = load_processed(ROOT / "data/processed/hergepred")
        _CONTEXT.update(
            data=data,
            views=load_biological_views(ROOT / "data/processed/hergepred/biological_views"),
            folds=load_hergepred_folds(ROOT / "data/raw/hergepred/dis_gene_cv10.json", data),
            lookup=LoreProjector.load(Path(lookup_path), n_diseases=data.n_diseases),
            statements=load_statement_cache(Path(cache_path)),
        )
        statements = _CONTEXT["statements"]
        if statements.n_diseases != data.n_diseases or len(statements.gene_degree) != data.n_genes:
            raise ValueError("statement cache dimensions do not match the benchmark")


def run_fold(fold_number: int, contract: dict, digest: str, directory: str, checkpoint_every: int):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=contract["threads"]):
        return _run_fold(fold_number, contract, digest, Path(directory), checkpoint_every)


def _run_fold(fold_number: int, contract: dict, digest: str, directory: Path, checkpoint_every: int):
    from collections import defaultdict
    import joblib
    import numpy as np
    from sklearn.model_selection import train_test_split
    from mfgh_gda.ablation_checkpoint import file_sha256
    from mfgh_gda.experiments import calibration_dataset
    from mfgh_gda.rank256_sirer import sirer_input, MODEL_VERSION
    from mfgh_gda.ranking import disease_ranking_metrics
    from mfgh_gda.rank256_global_scores import GlobalScoreCache
    from mfgh_gda.rank256_layered_ablation import (
        VERSION, ANCHOR_ID, METRIC_NAMES, METRIC_KS, atomic_json, read_json,
        settings_grid, effective_params, fit_setting, validate_metrics, validate_report,
        calibration_features, array_sha256,
    )
    from mfgh_gda.splits import pairs_to_matrix
    from mfgh_gda.v5_features import build_final21_scorer

    started = time.perf_counter()
    fold_dir = directory / f"fold_{fold_number:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    result_path = fold_dir / "result.json"
    if result_path.exists():
        report = read_json(result_path)
        validate_report(report, digest, fold_number)
        return report
    grid = settings_grid(contract["experiment"])
    expected_ids = {setting.setting_id for setting in grid}
    seed = contract["seed"] + fold_number - 1
    data, views = _CONTEXT["data"], _CONTEXT["views"]
    lookup, statements = _CONTEXT["lookup"], _CONTEXT["statements"]
    outer_train, test_positive, invalid = _CONTEXT["folds"][fold_number - 1]
    fit_positive, calibration_positive = train_test_split(outer_train, test_size=0.1, random_state=seed)
    if contract["smoke"]:
        calibration_positive = calibration_positive[:256]

    def log(message):
        print(f"fold={fold_number} {message}", flush=True)

    training_path = fold_dir / "training_state.json"
    training = {"contract_sha256": digest, "fold": fold_number, "models": {}}
    if training_path.exists():
        training = read_json(training_path)
        if training.get("contract_sha256") != digest or training.get("fold") != fold_number:
            raise ValueError(f"fold {fold_number}: incompatible training checkpoint")
        if not isinstance(training.get("models"), dict) or set(training["models"]) - expected_ids:
            raise ValueError(f"fold {fold_number}: unexpected trained setting")
    models = {}
    for setting in grid:
        name = setting.setting_id
        if name not in training["models"]:
            continue
        entry = training["models"][name]
        history = entry["history"]
        if (history.get("setting") != setting.record()
                or history.get("effective_params") != effective_params(setting, contract["smoke"])
                or history.get("model_seed") != seed + 3001 or history.get("input_width") != setting.input_width):
            raise ValueError(f"fold {fold_number}: incompatible trained model {name}")
        model_path = fold_dir / f"{name}.joblib"
        if not model_path.is_file() or file_sha256(model_path) != entry["model_sha256"]:
            raise ValueError(f"model file missing or checksum differs: {model_path}")
        models[name] = joblib.load(model_path)
    log(f"training_completed_settings={len(models)}/{len(grid)}")
    log("fitting_fold_PCA")
    lookup.fit(fit_positive[:, 0], fit_positive[:, 1], seed=seed)

    if len(models) < len(grid):
        log("building_shared_calibration_features")
        scorer = build_final21_scorer(
            pairs_to_matrix(fit_positive, data.association.shape), views,
            matrix_rank=contract["matrix_rank"], hypergraph_rank=contract["hypergraph_rank"], seed=seed,
        )
        batch = calibration_dataset(
            scorer, data.association, calibration_positive,
            same_disease_repeats=max(s.params["same_disease_repeats"] for s in grid), seed=seed + 1000,
        )
        features = calibration_features(batch, lookup, statements)
        del scorer
        gc.collect()
        for setting in grid:
            name = setting.setting_id
            if name in models:
                continue
            log(f"training setting={name} effective_params={effective_params(setting, contract['smoke'])}")
            training_started = time.perf_counter()
            model, history = fit_setting(features, batch, setting, seed, contract["smoke"])
            model_path = fold_dir / f"{name}.joblib"
            temporary = model_path.with_suffix(".joblib.tmp")
            joblib.dump(model, temporary, compress=3)
            temporary.replace(model_path)
            history["fit_seconds"] = float(time.perf_counter() - training_started)
            models[name] = model
            training["models"][name] = {
                "history": history, "model_sha256": file_sha256(model_path),
            }
            atomic_json(training_path, training)
            log(f"training_complete setting={name} seconds={history['fit_seconds']:.1f}")
        del batch, features
        gc.collect()

    train_by_disease, test_by_disease = defaultdict(set), defaultdict(set)
    for gene, disease in outer_train:
        train_by_disease[int(disease)].add(int(gene))
    for gene, disease in test_positive:
        test_by_disease[int(disease)].add(int(gene))
    disease_items = sorted(test_by_disease.items())
    if contract["smoke"]:
        disease_items = disease_items[:4]
    if not disease_items:
        raise ValueError(f"fold {fold_number} has no evaluable diseases")
    universe = np.unique(outer_train[:, 0])
    candidate_count = sum(len(universe) - len(train_by_disease[d]) for d, _ in disease_items)
    progress_path = fold_dir / "evaluation.partial.json"
    progress = {
        "contract_sha256": digest, "fold": fold_number,
        "disease_ids": [d for d, _ in disease_items],
        "diseases_completed": 0, "candidate_pairs_completed": 0,
        "metric_sums": {name: {metric: 0.0 for metric in METRIC_NAMES} for name in expected_ids},
        "evaluation_seconds": 0.0,
        "subgroup_diseases": {section: 0 for section in ("with_statement_macro", "no_statement_macro")},
        "subgroup_metric_sums": {
            section: {name: {metric: 0.0 for metric in METRIC_NAMES} for name in expected_ids}
            for section in ("with_statement_macro", "no_statement_macro")
        },
    }
    if progress_path.exists():
        saved = read_json(progress_path)
        for key in ("contract_sha256", "fold", "disease_ids"):
            if saved.get(key) != progress[key]:
                raise ValueError(f"fold {fold_number}: evaluation checkpoint differs at {key}")
        count = saved.get("diseases_completed")
        if type(count) is not int or not 0 <= count <= len(disease_items):
            raise ValueError("invalid saved disease count")
        seen_pairs = sum(len(universe) - len(train_by_disease[d]) for d, _ in disease_items[:count])
        if saved.get("candidate_pairs_completed") != seen_pairs:
            raise ValueError("invalid saved candidate count")
        if set(saved.get("metric_sums", {})) != expected_ids:
            raise ValueError("evaluation checkpoint is missing settings")
        for sums in saved["metric_sums"].values():
            validate_metrics(sums, upper_bound=count)
        if not np.isfinite(saved.get("evaluation_seconds", float("nan"))) or saved["evaluation_seconds"] < 0:
            raise ValueError("invalid saved evaluation time")
        for section in ("with_statement_macro", "no_statement_macro"):
            subgroup_count = saved.get("subgroup_diseases", {}).get(section)
            if type(subgroup_count) is not int or not 0 <= subgroup_count <= count:
                raise ValueError("invalid saved subgroup disease count")
            blocks = saved.get("subgroup_metric_sums", {}).get(section, {})
            if set(blocks) != expected_ids:
                raise ValueError("incomplete saved subgroup settings")
            for sums in blocks.values():
                validate_metrics(sums, upper_bound=subgroup_count)
        progress = saved
        log(f"resuming_evaluation_from_disease={count + 1}/{len(disease_items)}")

    log(f"global_score_cache_bytes={candidate_count * (1 + 4 * len(grid))}")
    with GlobalScoreCache(
        fold_dir / "global_score_cache", candidate_count,
        [s.setting_id for s in grid], progress["candidate_pairs_completed"],
    ) as global_cache:
        if progress["diseases_completed"] < len(disease_items):
            log("rebuilding_outer_training_graph")
            scorer = build_final21_scorer(
                pairs_to_matrix(outer_train, data.association.shape), views,
                matrix_rank=contract["matrix_rank"], hypergraph_rank=contract["hypergraph_rank"], seed=seed,
            )
            evaluation_started = time.perf_counter()
            prior_evaluation = progress["evaluation_seconds"]
            for index in range(progress["diseases_completed"], len(disease_items)):
                disease, relevant = disease_items[index]
                candidates = np.asarray(
                    [g for g in universe if int(g) not in train_by_disease[disease]], dtype=np.int64,
                )
                pairs = np.column_stack((candidates, np.full(len(candidates), disease, dtype=np.int64)))
                counts = statements.lookup(pairs[:, 0], pairs[:, 1])
                _, features = sirer_input(
                    scorer.pair_features(pairs), lookup.transform(pairs[:, 0], pairs[:, 1]), counts,
                )
                has_statement = counts[:, 0] > 0
                relevant_mask = np.isin(candidates, list(relevant))
                cache_begin = progress["candidate_pairs_completed"]
                global_cache.write("labels", cache_begin, relevant_mask.astype(np.int8))
                subgroups = {
                    "with_statement_macro": (has_statement, set(candidates[has_statement & relevant_mask].tolist())),
                    "no_statement_macro": (~has_statement, set(candidates[~has_statement & relevant_mask].tolist())),
                }
                for setting in grid:
                    name = setting.setting_id
                    model_features = np.ascontiguousarray(features[:, setting.columns], dtype=np.float32)
                    scores = models[name].predict_proba(model_features)[:, 1].astype(np.float32)
                    if not np.isfinite(scores).all():
                        raise FloatingPointError(f"fold {fold_number}, {name}: non-finite scores")
                    global_cache.write(name, cache_begin, scores)
                    metrics = disease_ranking_metrics(scores, candidates, relevant, ks=METRIC_KS)
                    validate_metrics(metrics)
                    for metric, value in metrics.items():
                        progress["metric_sums"][name][metric] += float(value)
                    for section, (mask, subgroup_relevant) in subgroups.items():
                        if subgroup_relevant:
                            subgroup_metrics = disease_ranking_metrics(
                                scores[mask], candidates[mask], subgroup_relevant, ks=METRIC_KS,
                            )
                            validate_metrics(subgroup_metrics)
                            for metric, value in subgroup_metrics.items():
                                progress["subgroup_metric_sums"][section][name][metric] += float(value)
                for section, (_mask, subgroup_relevant) in subgroups.items():
                    progress["subgroup_diseases"][section] += int(bool(subgroup_relevant))
                scorer.clear_path_cache()
                progress["diseases_completed"] = index + 1
                progress["candidate_pairs_completed"] += len(candidates)
                if (index + 1) % checkpoint_every == 0 or index + 1 == len(disease_items):
                    progress["evaluation_seconds"] = prior_evaluation + time.perf_counter() - evaluation_started
                    global_cache.flush()
                    atomic_json(progress_path, progress)
                    log(f"evaluating diseases={index + 1}/{len(disease_items)} checkpoint_saved")
            del scorer, features
        if progress["candidate_pairs_completed"] != candidate_count:
            raise ValueError("full candidate evaluation count mismatch")
        global_metrics = global_cache.metrics(
            progress["candidate_pairs_completed"], digest, fold_dir / "global_metrics.partial.json", log,
        )
        report = {
            "version": VERSION, "status": "complete", "contract_sha256": digest,
            "model_version": MODEL_VERSION, "experiment": contract["experiment"],
            "subgroup_diseases": progress["subgroup_diseases"],
            "pca_components_sha256": array_sha256(lookup.pca.components_),
            "pca_mean_sha256": array_sha256(lookup.pca.mean_),
            "fold": fold_number, "seed": seed, "smoke": contract["smoke"],
            "train_edges": int(len(outer_train)), "test_edges": int(len(test_positive)),
            "invalid_edges": int(len(invalid)), "evaluated_diseases": len(disease_items),
            "candidate_pairs": int(candidate_count), "global_metrics_computed": True,
            "settings": {
                s.setting_id: {
                    "setting": s.record(),
                    "global": global_metrics[s.setting_id],
                    "training": training["models"][s.setting_id]["history"],
                    "macro": {key: value / len(disease_items)
                              for key, value in progress["metric_sums"][s.setting_id].items()},
                    **{
                        section: {
                            key: value / progress["subgroup_diseases"][section]
                            for key, value in progress["subgroup_metric_sums"][section][s.setting_id].items()
                        } if progress["subgroup_diseases"][section] else {}
                        for section in ("with_statement_macro", "no_statement_macro")
                    },
                } for s in grid
            },
            "evaluation_seconds": progress["evaluation_seconds"],
            "this_invocation_seconds": float(time.perf_counter() - started),
        }
        validate_report(report, digest, fold_number)
        atomic_json(result_path, report)
    global_cache.remove()
    log(f"complete anchor_macro_AP={report['settings'][ANCHOR_ID]['macro']['AP']:.6f} result={result_path}")
    del models
    gc.collect()
    return report


def run(args):
    from mfgh_gda.ablation_checkpoint import run_fingerprints
    from mfgh_gda.rank256_sirer import RAW_COLUMNS, FULL_WIDTH, FEATURE_NAMES, MODEL_VERSION
    from mfgh_gda.lore_features import resolve_lore_lookup
    from mfgh_gda.rank256_layered_ablation import (
        VERSION, ANCHOR_PARAMS, METRIC_NAMES, METRIC_KS, GLOBAL_METRIC_NAMES,
        design_record, atomic_json, read_json,
        settings_grid, contract_digest, exclusive_run_lock, summarize, validate_report,
    )

    lookup = resolve_lore_lookup(args.lore_lookup)
    if lookup is None:
        raise SystemExit("Missing pair_embedding_lookup.npz; pass --lore-lookup /absolute/path/to/file.npz")
    lookup, cache = lookup.resolve(), args.cache.resolve()
    if not cache.is_file():
        raise SystemExit(f"Missing statement cache: {cache}; pass --cache")
    output = args.output_dir or ROOT / "results" / (
        ("smoke_" if args.smoke else "") + "rank256_layered_ablation_" + args.experiment
    )
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    results_root = (ROOT / "results").resolve()
    if not output.is_relative_to(results_root) or output == results_root:
        raise SystemExit("--output-dir must be a dedicated directory below this project's results/")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if not manifest_path.exists() and any(p.name != ".run.lock" for p in output.iterdir()):
        raise SystemExit(f"refusing to use a nonempty directory without an experiment manifest: {output}")

    with exclusive_run_lock(output):
        print("checking_code_and_input_fingerprints", flush=True)
        fingerprints = run_fingerprints(ROOT, Path(__file__), source_dependencies(), lookup, cache)
        contract = {
            "version": VERSION, "model_version": MODEL_VERSION, "experiment": args.experiment,
            "smoke": bool(args.smoke), "seed": args.seed, "threads": args.threads,
            "matrix_rank": 16 if args.smoke else 256,
            "hypergraph_rank": 16 if args.smoke else 128,
            "raw_columns": list(RAW_COLUMNS), "input_width": FULL_WIDTH,
            "feature_names": list(FEATURE_NAMES), "matrix_prefix_ranks": [256],
            "calibration_projection": "anchor_first_four_blocks_then_extra_unknowns",
            "pca_dim": 16, "calibration_fraction": 0.1,
            "uniform_unknown_per_positive": 1, "model_seed_offset": 3001,
            "sampler_seed_offset": 1000, "balance_seed_offset": 97,
            "score_dtype": "float32", "metric_names": list(METRIC_NAMES),
            "global_metrics_computed": True,
            "global_metric_names": list(GLOBAL_METRIC_NAMES), "metric_ks": list(METRIC_KS),
            "global_aupr_definition": "sklearn average_precision_score on all fold candidates",
            "global_score_cache": "disk_float32_checkpoint_aligned_v1",
            "design": design_record(args.experiment),
            "anchor_params": ANCHOR_PARAMS,
            "grid": [s.record() for s in settings_grid(args.experiment)],
            "fingerprints": fingerprints,
        }
        digest = contract_digest(contract)
        if manifest_path.exists():
            saved = read_json(manifest_path)
            if saved.get("contract") != contract or saved.get("contract_sha256") != digest:
                old = saved.get("contract", {})
                differences = [key for key in sorted(set(old) | set(contract)) if old.get(key) != contract.get(key)]
                raise SystemExit(f"Incompatible run: {differences}. Keep existing files; choose a new --output-dir.")
            if not isinstance(saved.get("folds_requested"), int) or args.folds < saved["folds_requested"]:
                raise SystemExit("Only increasing --folds is allowed for an existing result directory")
        manifest = {
            "contract": contract, "contract_sha256": digest, "folds_requested": args.folds,
            "input_paths": {"lore_lookup": str(lookup), "statement_cache": str(cache)},
            "workers_last_invocation": args.workers,
        }
        atomic_json(manifest_path, manifest)
        reports = []
        for fold in range(1, args.folds + 1):
            path = output / f"fold_{fold:02d}" / "result.json"
            if path.exists():
                report = read_json(path)
                validate_report(report, digest, fold)
                reports.append(report)
        summary_path = output / "summary.json"
        atomic_json(summary_path, summarize(reports, manifest))
        completed = {report["fold"] for report in reports}
        pending = [fold for fold in range(1, args.folds + 1) if fold not in completed]
        print(f"device=cpu workers={args.workers} threads_per_worker={args.threads} "
              f"settings_per_fold={len(settings_grid(args.experiment))} completed_folds={len(completed)}/{args.folds}", flush=True)
        if not pending:
            print(f"already_complete={summary_path}", flush=True)
            return
        print(f"pending_fold_ids={pending}", flush=True)

        def accept(report):
            reports.append(report)
            atomic_json(summary_path, summarize(reports, manifest))
            print(f"completed_folds={len(reports)}/{args.folds} summary={summary_path}", flush=True)

        if args.workers == 1:
            init_worker(str(lookup), str(cache), args.threads)
            for fold in pending:
                accept(run_fold(fold, contract, digest, str(output), args.checkpoint_every))
        else:
            with ProcessPoolExecutor(
                max_workers=min(args.workers, len(pending)),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=init_worker, initargs=(str(lookup), str(cache), args.threads),
            ) as pool:
                futures = {pool.submit(run_fold, fold, contract, digest, str(output), args.checkpoint_every): fold
                           for fold in pending}
                try:
                    for future in as_completed(futures):
                        accept(future.result())
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        print(f"saved={summary_path}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    # Set these BEFORE numerical imports; spawned workers inherit the limits.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    run(args)


if __name__ == "__main__":
    main()
