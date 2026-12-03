"""CPU-only, resumable execution of two fixed evidence studies.

Numerical imports are delayed until the entrypoint has set thread limits.
Historical experiment code and result files are never rewritten here.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
_CONTEXT = {}


def source_dependencies():
    pending = ["evidence_study_runner", "evidence_study_design", "rank256_sirer", "rank256_experiments",
               "ablation_checkpoint", "data", "features", "splits", "experiments", "fusion",
               "lore_features", "sirer_evidence_audit", "v5_features", "ranking"]
    seen = set()
    while pending:
        path = ROOT / "src/mfgh_gda" / (pending.pop() + ".py")
        if path in seen:
            continue
        if not path.is_file():
            raise FileNotFoundError(path)
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                pending.append(node.module.split(".")[0])
    return tuple(sorted(seen))


def peak_process_rss():
    try:
        if os.name != "nt":
            import resource
            import sys
            size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(size if sys.platform == "darwin" else size * 1024)
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return int(counters.PeakWorkingSetSize)
    except (ImportError, OSError, AttributeError):
        return None


def init_worker(lookup_path, cache_path, threads):
    from threadpoolctl import threadpool_limits
    from .data import load_processed
    from .features import load_biological_views
    from .lore_features import LoreProjector
    from .sirer_evidence_audit import load_statement_cache
    from .splits import load_hergepred_folds
    with threadpool_limits(limits=threads):
        print(f"worker_pid={os.getpid()} loading_inputs threads={threads}", flush=True)
        data = load_processed(ROOT / "data/processed/hergepred")
        statements = load_statement_cache(Path(cache_path))
        if statements.n_diseases != data.n_diseases or len(statements.gene_degree) != data.n_genes:
            raise ValueError("statement cache dimensions differ from benchmark")
        _CONTEXT.update(data=data, statements=statements,
                        views=load_biological_views(ROOT / "data/processed/hergepred/biological_views"),
                        lookup=LoreProjector.load(Path(lookup_path), n_diseases=data.n_diseases),
                        folds=load_hergepred_folds(ROOT / "data/raw/hergepred/dis_gene_cv10.json", data))


def ranked_record(values, candidates, targets, target_has_statement, has_statement):
    import numpy as np
    order = np.argsort(-values.astype(np.float64), kind="stable")
    rank = np.empty(len(candidates), dtype=np.int64); rank[order] = np.arange(1, len(candidates) + 1)
    positions = np.searchsorted(candidates, targets)
    found = positions < len(candidates)
    found &= candidates[np.minimum(positions, len(candidates) - 1)] == targets
    full = {str(int(g)): int(rank[p]) if ok else None for g, p, ok in zip(targets, positions, found)}
    subgroups = {}
    for section, mask, target_mask in (("with_statement", has_statement, target_has_statement),
                                       ("no_statement", ~has_statement, ~target_has_statement)):
        subrank = np.empty(len(candidates), dtype=np.int64)
        subrank[order] = np.cumsum(mask[order])
        positives = {str(int(g)): int(subrank[p]) if ok else None
                     for g, p, ok, selected in zip(targets, positions, found, target_mask) if selected}
        subgroups[section] = {"candidate_count": int(mask.sum()), "positive_ranks": positives}
    return {"candidate_count": len(candidates), "positive_ranks": full, "subgroups": subgroups}


def recover_records(path, committed_diseases, expected_ids, fold, cid):
    """Retain only the last committed query batches after an interrupted write."""
    import json
    if not path.exists():
        if committed_diseases:
            raise ValueError("committed checkpoint has no rank records")
        return
    committed = set(committed_diseases)
    seen = set()
    temporary = path.with_suffix(".recover.tmp")
    with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as target:
        while True:
            line = source.readline()
            if not line:
                break
            try:
                record = json.loads(line)
            except ValueError:
                if source.read().strip():
                    raise ValueError("corrupt rank log before file tail")
                break
            if record["disease"] not in committed:
                continue
            key = (record["disease"], record["setting"])
            if (record["fold"] != fold or record["condition"] != cid or record["setting"] not in expected_ids or key in seen):
                raise ValueError("incompatible or repeated committed rank record")
            seen.add(key); target.write(line)
        target.flush(); os.fsync(target.fileno())
    if len(seen) != len(committed) * len(expected_ids):
        raise ValueError("committed rank records are missing queries/settings")
    temporary.replace(path)


def run_condition(fold, retention, contract, digest, directory, checkpoint_every):
    import json
    from collections import defaultdict
    import joblib
    import numpy as np
    from sklearn.model_selection import train_test_split
    from .ablation_checkpoint import file_sha256
    from .evidence_study_design import (VERSION, SECTIONS, grid, condition_id, retained_indices,
                                        matched_permutation, metric_blocks, validate_condition)
    from .experiments import calibration_dataset
    from .fusion import _base_models, balance_train_indices
    from .rank256_experiments import calibration_features, array_sha256
    from .rank256_sirer import sirer_input
    from .sirer_parameter_sensitivity import METRIC_NAMES, atomic_json, read_json, validate_metrics
    from .splits import pairs_to_matrix
    from .v5_features import build_final21_scorer

    started = time.perf_counter()
    study, seed = contract["study"], contract["seed"] + fold - 1
    cid = condition_id(retention)
    folder = Path(directory) / f"fold_{fold:02d}" / cid
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "result.json"
    if result_path.exists():
        report = read_json(result_path); validate_condition(report, contract, digest, fold, retention)
        return report
    def log(message):
        print(f"study={study} fold={fold} retention={retention:g} {message}", flush=True)

    data, views, lookup, statements = (_CONTEXT[k] for k in ("data", "views", "lookup", "statements"))
    original, tests, invalid = _CONTEXT["folds"][fold - 1]
    indices = retained_indices(len(original), retention, seed)
    retained = original[indices]
    graph, calibration = train_test_split(retained, test_size=0.1, random_state=seed)
    if contract["smoke"]:
        calibration = calibration[:256]
    linear = lambda a: a[:, 0] * data.n_diseases + a[:, 1]
    if np.intersect1d(linear(original), np.r_[linear(tests), linear(invalid)]).size or np.intersect1d(linear(graph), linear(calibration)).size:
        raise ValueError("association split leakage")
    definitions = grid(study)
    model_ids = {d["model"] for d in definitions}
    ids = [d["id"] for d in definitions]
    params = {k: v for k, v in contract["anchor_params"].items() if k != "same_disease_repeats"}
    if contract["smoke"]:
        params["max_iter"] = 2
    history_path = folder / "training_state.json"
    history = read_json(history_path) if history_path.exists() else {"contract_sha256": digest, "fold": fold, "retention": retention, "models": {}}
    if history["contract_sha256"] != digest or history["fold"] != fold or history["retention"] != retention or set(history["models"]) - model_ids:
        raise ValueError("incompatible model checkpoint")
    models = {}
    for name, entry in history["models"].items():
        if file_sha256(folder / f"{name}.joblib") != entry["sha256"]:
            raise ValueError("saved model checksum differs")
        models[name] = joblib.load(folder / f"{name}.joblib")
    lookup.fit(graph[:, 0], graph[:, 1], seed=seed)
    split_hashes = {k: array_sha256(v) for k, v in {"retained_indices": indices, "graph_pairs": graph,
                    "calibration_pairs": calibration, "PCA_components": lookup.pca.components_, "PCA_mean": lookup.pca.mean_}.items()}
    if history.get("split_hashes") is not None and history["split_hashes"] != split_hashes:
        raise ValueError("reconstructed splits or PCA differ")
    history["split_hashes"] = split_hashes
    if len(models) < len(model_ids):
        step = time.perf_counter(); log(f"building_calibration trained={len(models)}/{len(model_ids)}")
        scorer = build_final21_scorer(pairs_to_matrix(graph, data.association.shape), views,
                                      matrix_rank=contract["matrix_rank"], hypergraph_rank=contract["hypergraph_rank"], seed=seed)
        batch = calibration_dataset(scorer, data.association, calibration, same_disease_repeats=2, seed=seed + 1000)
        x = calibration_features(batch, lookup, statements)
        counts = statements.lookup(batch.gene_ids, batch.disease_ids)
        balanced = balance_train_indices(np.arange(len(batch.labels), dtype=np.int64), batch.labels, seed + 3001 + 97)
        arrays = dict(features=x, counts=counts, labels=batch.labels, genes=batch.gene_ids, diseases=batch.disease_ids,
                      pair_ids=batch.pair_ids, balanced_indices=balanced, graph_pairs=graph, calibration_pairs=calibration,
                      retained_indices=indices)
        hashes = {k: array_sha256(v) for k, v in arrays.items()}
        snapshot = folder / "calibration_inputs.npz"
        if snapshot.exists():
            with np.load(snapshot, allow_pickle=False) as saved:
                if set(saved.files) != set(arrays) or any(array_sha256(saved[k]) != h for k, h in hashes.items()):
                    raise ValueError("saved calibration snapshot differs")
        else:
            temp = snapshot.with_suffix(".npz.tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            temp.replace(snapshot)
        inputs = {"array_hashes": hashes, "snapshot_sha256": file_sha256(snapshot), "retained_edges": len(retained),
                  "graph_edges": len(graph), "calibration_positives": len(calibration), "balanced_rows": len(balanced)}
        if history.get("inputs") is not None and history["inputs"] != inputs:
            raise ValueError("calibration inputs differ from checkpoint")
        history["inputs"] = inputs
        history.setdefault("calibration_build_seconds", time.perf_counter() - step)
        del scorer
        gc.collect()
        for definition in definitions:
            name = definition["model"]
            if name in models:
                continue
            model_x, audit = x, None
            if name.startswith("train_shuffle_"):
                model_x, audit, donor = matched_permutation(x, counts, batch.disease_ids, seed=seed,
                                                           repeat=definition["repeat"], role=1)
                audit["donor_sha256"] = array_sha256(donor)
            width = definition["width"]
            model_x = np.ascontiguousarray(model_x[:, :width], dtype=np.float32)
            model = _base_models(seed + 3001, fast=True)["histogram_boosting"]
            model.set_params(**params, early_stopping=False)
            log(f"training={name} width={width}"); step = time.perf_counter()
            model.fit(model_x[balanced], batch.labels[balanced])
            fit_seconds = time.perf_counter() - step
            path = folder / f"{name}.joblib"; temp = path.with_suffix(".joblib.tmp")
            joblib.dump(model, temp, compress=3); temp.replace(path)
            models[name] = model
            history["models"][name] = {"sha256": file_sha256(path), "width": width, "params": params,
                                        "training_features_sha256": array_sha256(model_x),
                                        "fit_seconds": fit_seconds, "permutation_audit": audit}
            atomic_json(history_path, history)
            log(f"trained={name} seconds={fit_seconds:.1f}")
        del arrays, x, counts, batch, model_x, balanced
        gc.collect()
    else:
        if file_sha256(folder / "calibration_inputs.npz") != history["inputs"]["snapshot_sha256"]:
            raise ValueError("saved calibration archive differs")

    known, relevant = defaultdict(set), defaultdict(set)
    for gene, disease in original:
        known[int(disease)].add(int(gene))
    for gene, disease in tests:
        relevant[int(disease)].add(int(gene))
    universe = np.unique(original[:, 0])
    items = sorted(relevant.items())[:4] if contract["smoke"] else sorted(relevant.items())
    retained_degree = np.bincount(retained[:, 1], minlength=data.n_diseases)
    progress_path = folder / "evaluation.partial.json"
    progress = {"contract_sha256": digest, "fold": fold, "condition": cid, "disease_ids": [d for d, _ in items],
                "completed": 0, "candidate_pairs": 0, "counts": {s: 0 for s in SECTIONS},
                "sums": {s: {name: {m: 0.0 for m in METRIC_NAMES} for name in ids} for s in SECTIONS},
                "feature_seconds": 0.0, "prediction_seconds": {name: 0.0 for name in ids},
                "permutation_audits": {str(i): {k: 0 for k in ("rows", "statement_rows", "exchangeable_rows", "exchangeable_groups", "donor_moved_rows", "semantic_changed_rows")}
                                       for i in range(1, 4)} if study == "semantic" else {}}
    if progress_path.exists():
        saved = read_json(progress_path)
        if any(saved[k] != progress[k] for k in ("contract_sha256", "fold", "condition", "disease_ids")):
            raise ValueError("evaluation checkpoint scope differs")
        done = saved["completed"]
        if type(done) is not int or not 0 <= done <= len(items):
            raise ValueError("invalid completed query count")
        if saved["candidate_pairs"] != sum(len(universe) - len(known[d]) for d, _ in items[:done]):
            raise ValueError("candidate checkpoint count differs")
        for s in SECTIONS:
            if not 0 <= saved["counts"][s] <= done or set(saved["sums"][s]) != set(ids):
                raise ValueError("invalid subgroup checkpoint")
            for block in saved["sums"][s].values():
                validate_metrics(block, upper_bound=saved["counts"][s])
        progress = saved
    record_path = folder / "disease_ranks.jsonl"
    recover_records(record_path, progress["disease_ids"][:progress["completed"]], ids, fold, cid)
    graph_scorer = None
    if progress["completed"] < len(items):
        log("building_evaluation_graph")
        step = time.perf_counter()
        graph_scorer = build_final21_scorer(pairs_to_matrix(retained, data.association.shape), views,
                                            matrix_rank=contract["matrix_rank"], hypergraph_rank=contract["hypergraph_rank"], seed=seed)
        progress.setdefault("evaluation_graph_seconds", time.perf_counter() - step)
    with record_path.open("a", encoding="utf-8") as stream:
        for start in range(progress["completed"], len(items), contract["batch_diseases"]):
            chunk = items[start:start + contract["batch_diseases"]]
            feature_parts = {"real": []}; blocks = []
            step = time.perf_counter()
            for disease, targets in chunk:
                candidates = np.asarray([g for g in universe if int(g) not in known[disease]], dtype=np.int64)
                diseases = np.full(len(candidates), disease, dtype=np.int64)
                counts = statements.lookup(candidates, diseases)
                _, full_x = sirer_input(graph_scorer.pair_features(np.column_stack((candidates, diseases))), lookup.transform(candidates, diseases), counts)
                feature_parts["real"].append(full_x)
                audits = {}
                if study == "semantic":
                    for repeat in range(1, 4):
                        permuted, audit, _ = matched_permutation(full_x, counts, diseases, seed=seed, repeat=repeat, role=2, query=disease)
                        feature_parts.setdefault(f"perm_{repeat}", []).append(permuted)
                        audits[str(repeat)] = audit
                targets = np.asarray(sorted(targets), dtype=np.int64)
                target_counts = statements.lookup(targets, np.full(len(targets), disease))
                metadata = {"original_train_degree": len(known[disease]), "retained_train_degree": int(retained_degree[disease]),
                            "vector_coverage": float(np.mean(full_x[:, 22])), "statement_coverage": float(np.mean(counts[:, 0] > 0))}
                blocks.append((disease, candidates, targets, target_counts[:, 0] > 0, counts[:, 0] > 0, metadata, audits))
                graph_scorer.clear_path_cache()
            feature_bank = {k: np.ascontiguousarray(np.vstack(v), dtype=np.float32) for k, v in feature_parts.items()}
            progress["feature_seconds"] += time.perf_counter() - step
            scores = {}
            for definition in definitions:
                name = definition["id"]
                key = f"perm_{definition['repeat']}" if name.startswith("frozen_shuffle_") else "real"
                step = time.perf_counter()
                values = models[definition["model"]].predict_proba(feature_bank[key][:, :definition["width"]])[:, 1].astype(np.float32)
                progress["prediction_seconds"][name] += time.perf_counter() - step
                if not np.isfinite(values).all():
                    raise FloatingPointError("nonfinite study scores")
                scores[name] = values
            offset = 0
            for disease, candidates, targets, target_has, has_statement, metadata, audits in blocks:
                n = len(candidates)
                for section, count in (("all", True), ("with_statement", bool(target_has.any())), ("no_statement", bool((~target_has).any()))):
                    progress["counts"][section] += count
                for name in ids:
                    record = ranked_record(scores[name][offset:offset+n], candidates, targets, target_has, has_statement)
                    record.update(fold=fold, condition=cid, setting=name, disease=disease, metadata=metadata)
                    if name.startswith("frozen_shuffle_"):
                        record["permutation_audit"] = audits[name.rsplit("_", 1)[1]]
                    for section, values in metric_blocks(record).items():
                        for metric, value in values.items():
                            progress["sums"][section][name][metric] += value
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                for repeat, audit in audits.items():
                    for k, value in audit.items():
                        progress["permutation_audits"][repeat][k] += value
                progress["candidate_pairs"] += n
                offset += n
            progress["completed"] = start + len(chunk)
            # --checkpoint-every is a minimum interval; full disease batches commit together.
            if progress["completed"] % checkpoint_every < len(chunk) or progress["completed"] == len(items):
                stream.flush(); os.fsync(stream.fileno())
                atomic_json(progress_path, progress)
            log(f"evaluated={progress['completed']}/{len(items)}")
            del feature_parts, feature_bank, blocks, scores
    report = {"version": VERSION, "study": study, "contract_sha256": digest, "fold": fold, "retention": retention,
              "status": "complete", "queries": len(items), "candidate_pairs": progress["candidate_pairs"],
              "subgroup_counts": progress["counts"], "settings": {
                  name: {s: {metric: total / progress["counts"][s] for metric, total in progress["sums"][s][name].items()}
                         if progress["counts"][s] else {} for s in SECTIONS} for name in ids},
              "training": history, "evaluation_permutation_audits": progress["permutation_audits"],
              "prediction_seconds": progress["prediction_seconds"], "feature_seconds": progress["feature_seconds"],
              "evaluation_graph_seconds": progress.get("evaluation_graph_seconds", 0.0),
              "disease_ranks_sha256": file_sha256(record_path),
              "process_lifetime_peak_rss_bytes": peak_process_rss(),
              "this_invocation_seconds": time.perf_counter() - started}
    validate_condition(report, contract, digest, fold, retention)
    atomic_json(result_path, report)
    log(f"complete full_AP={report['settings']['full']['all']['AP']:.6f}")
    del models, graph_scorer
    gc.collect()
    return report


def run_fold(fold, contract, digest, directory, checkpoint_every):
    from threadpoolctl import threadpool_limits
    from .evidence_study_design import condition_id, validate_condition
    from .sirer_parameter_sensitivity import atomic_json, read_json
    path = Path(directory) / f"fold_{fold:02d}" / "result.json"
    with threadpool_limits(limits=contract["threads"]):
        if path.exists():
            report = read_json(path)
            validate_fold(report, contract, digest, fold)
            return report
        reports = {condition_id(r): run_condition(fold, r, contract, digest, directory, checkpoint_every)
                   for r in contract["retentions"]}
        report = {"fold": fold, "contract_sha256": digest, "conditions": reports}
        atomic_json(path, report)
        return report


def validate_fold(report, contract, digest, fold):
    from .evidence_study_design import condition_id, validate_condition
    if report["fold"] != fold or report["contract_sha256"] != digest or set(report["conditions"]) != {condition_id(r) for r in contract["retentions"]}:
        raise ValueError("incompatible study fold report")
    for retention in contract["retentions"]:
        validate_condition(report["conditions"][condition_id(retention)], contract, digest, fold, retention)


def main(study, runner_path):
    parser = argparse.ArgumentParser(description=f"Rank256 {study} evidence study; CPU, manual launch")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-diseases", type=int, default=16)
    parser.add_argument("--checkpoint-every", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lore-lookup", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/lore/sirer_statement_cache.npz")
    args = parser.parse_args()
    if not 1 <= args.folds <= 10 or min(args.threads, args.workers, args.batch_diseases, args.checkpoint_every) < 1 or not 0 <= args.seed < 2**32 - 10000:
        parser.error("invalid fold, seed or resource settings")
    if args.smoke:
        args.folds = args.workers = 1
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    from .ablation_checkpoint import run_fingerprints
    from .evidence_study_design import VERSION, SEMANTIC_PLAN, SPARSITY_PLAN, RETENTIONS, grid, summarize
    from .lore_features import resolve_lore_lookup
    from .rank256_sirer import MODEL_VERSION, FEATURE_NAMES
    from .sirer_parameter_sensitivity import ANCHOR_PARAMS, atomic_json, read_json, contract_digest, exclusive_run_lock
    lookup = resolve_lore_lookup(args.lore_lookup)
    if lookup is None or not args.cache.is_file():
        raise SystemExit("Missing LORE lookup/cache; use --lore-lookup and --cache")
    lookup, cache = lookup.resolve(), args.cache.resolve()
    output = args.output_dir or ROOT / "results" / (("smoke_" if args.smoke else "") + f"rank256_{study}_study")
    output = (ROOT / output).resolve() if not output.is_absolute() else output.resolve()
    if output == ROOT / "results" or not output.is_relative_to((ROOT / "results").resolve()):
        raise SystemExit("Use a dedicated output directory inside results/")
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_run_lock(output):
        print("checking_code_and_input_fingerprints", flush=True)
        contract = {"version": VERSION, "model_version": MODEL_VERSION, "study": study,
                    "seed": args.seed, "threads": args.threads, "batch_diseases": args.batch_diseases, "smoke": args.smoke,
                    "matrix_rank": 16 if args.smoke else 256, "hypergraph_rank": 16 if args.smoke else 128,
                    "feature_names": list(FEATURE_NAMES), "anchor_params": ANCHOR_PARAMS,
                    "semantic_plan": SEMANTIC_PLAN if study == "semantic" else None,
                    "sparsity_plan": SPARSITY_PLAN if study == "sparsity" else None,
                    "retentions": [1.0] if study == "semantic" else list(RETENTIONS), "grid": grid(study),
                    "split_protocol": "official HerGePred outer folds, retained edges split 90/10 for graph/calibration",
                    "candidate_protocol": "original outer-training gene universe; exclude original disease training positives",
                    "unknown_sampling": "existing complete-known-pair exclusion mask, 1 uniform + 2 same-disease",
                    "global_AUC_AUPR_computed": False,
                    "fingerprints": run_fingerprints(ROOT, Path(runner_path), source_dependencies(), lookup, cache)}
        digest = contract_digest(contract)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            old = read_json(manifest_path)
            if old["contract"] != contract or old["contract_sha256"] != digest or args.folds < old["folds_requested"]:
                raise SystemExit("Incompatible run; preserve existing results and choose a new --output-dir")
        elif any(p.name != ".run.lock" for p in output.iterdir()):
            raise SystemExit("Nonempty output without manifest")
        manifest = {"contract": contract, "contract_sha256": digest, "folds_requested": args.folds,
                    "workers_last_invocation": args.workers,
                    "input_paths": {"lore_lookup": str(lookup), "statement_cache": str(cache)}}
        atomic_json(manifest_path, manifest)
        reports = []
        for fold in range(1, args.folds + 1):
            path = output / f"fold_{fold:02d}" / "result.json"
            if path.exists():
                report = read_json(path); validate_fold(report, contract, digest, fold); reports.append(report)
        completed = {r["fold"] for r in reports}
        pending = [f for f in range(1, args.folds + 1) if f not in completed]
        atomic_json(output / "summary.json", summarize(reports, manifest))
        def accept(report):
            reports.append(report)
            atomic_json(output / "summary.json", summarize(reports, manifest))
            print(f"completed_folds={len(reports)}/{args.folds}", flush=True)
        print(f"device=cpu study={study} workers={args.workers} threads={args.threads} pending={pending}", flush=True)
        if pending and args.workers == 1:
            init_worker(str(lookup), str(cache), args.threads)
            for fold in pending:
                accept(run_fold(fold, contract, digest, str(output), args.checkpoint_every))
        elif pending:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(pending)), mp_context=multiprocessing.get_context("spawn"),
                                     initializer=init_worker, initargs=(str(lookup), str(cache), args.threads)) as pool:
                futures = [pool.submit(run_fold, f, contract, digest, str(output), args.checkpoint_every) for f in pending]
                try:
                    for future in as_completed(futures):
                        accept(future.result())
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        print(f"saved={output / 'summary.json'}", flush=True)
