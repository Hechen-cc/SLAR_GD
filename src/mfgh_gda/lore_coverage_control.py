"""Isolate PCA semantics from literature availability using archived inputs.

Only a 14-column control is fitted. The full-model reference comes from frozen
positive ranks. No PCA is reconstructed, and no historical file is rewritten.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from importlib import metadata as package_metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import statistics


ROOT = Path(__file__).resolve().parents[2]
VERSION = "rank256-pca-coverage-control-v1"
CONTROL = "without_pca_keep_coverage"
FULL = "full_frozen"
COLUMNS = (*range(6), *range(22, 30))
PRIMARY = ("AP", "NDCG@10", "MRR", "P@1", "R@10", "HR@10")
_CONTEXT = {}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def sha256(path, *, source=False):
    from .ablation_checkpoint import file_sha256
    return file_sha256(Path(path), source=source)


def digest(value):
    from .sirer_parameter_sensitivity import contract_digest
    return contract_digest(value)


def runtime():
    return {"python": platform.python_version(), **{
        p: package_metadata.version(p) for p in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")}}


def select_control(features):
    import numpy as np
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[1] != 30 or not np.isfinite(x).all():
        raise ValueError("Expected 30 finite columns from the archived full model")
    if not np.isin(x[:, 22], (0, 1)).all():
        raise ValueError("Column 22 must be the original binary vector-coverage flag")
    return np.ascontiguousarray(x[:, COLUMNS], dtype=np.float32)


def coverage_lookup(keys, n_diseases, genes, diseases):
    import numpy as np
    query = np.asarray(genes, dtype=np.int64)*n_diseases+np.asarray(diseases, dtype=np.int64)
    if not len(keys):
        return np.zeros(query.shape, dtype=np.float32)
    positions = np.searchsorted(keys, query)
    found = (positions < len(keys)) & (keys[np.minimum(positions, len(keys)-1)] == query)
    return found.astype(np.float32)


def rank_block(scores, candidates, relevant):
    import numpy as np
    values = np.asarray(scores, dtype=np.float32)
    genes = np.asarray(candidates, dtype=np.int64)
    if values.shape != genes.shape or not np.isfinite(values).all() or np.any(np.diff(genes) <= 0):
        raise ValueError("Invalid scores or nonascending candidate order")
    order = np.argsort(-values.astype(np.float64), kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order)+1)
    locations = {int(g): int(r) for g, r in zip(genes, ranks) if int(g) in relevant}
    return {"candidate_count": len(genes), "positive_ranks": {str(g): locations.get(int(g)) for g in sorted(relevant)}}


def block_metrics(block):
    from .evidence_study_design import ranks_metrics
    from .ndcg_postprocess import ndcg_from_positive_ranks
    return {**ranks_metrics(block), **ndcg_from_positive_ranks(block["candidate_count"], block["positive_ranks"])}


def reference_records(folder, fold):
    from .ndcg_postprocess import iter_queries, validate_query
    rows = {}
    for disease, records in iter_queries(folder/"disease_ranks.jsonl", {"structure", "structure_lore", "full"}, fold, "retain_100"):
        validate_query(records)
        rows[disease] = records
    return rows


def inspect_source(root, source, lookup, cache):
    """Read and hash all source artifacts, without loading/fitting classifiers."""
    from .rank256_sirer import FEATURE_NAMES
    root, source, lookup, cache = map(lambda p: Path(p).resolve(), (root, source, lookup, cache))
    manifest = read_json(source/"manifest.json")
    c = manifest["contract"]
    if (c.get("version") != "rank256-evidence-studies-v1" or c.get("study") != "sparsity"
            or c.get("smoke") or c.get("matrix_rank") != 256 or c.get("hypergraph_rank") != 128
            or c.get("feature_names") != list(FEATURE_NAMES) or manifest["contract_sha256"] != digest(c)):
        raise ValueError("Use the completed, original rank256 sparsity-study archive")
    summary = read_json(source/"summary.json")
    if not summary.get("official_tenfold_complete") or summary.get("contract_sha256") != manifest["contract_sha256"]:
        raise ValueError("The reference must contain all ten completed original folds")
    fingerprints = c["fingerprints"]
    mismatches = []
    for name, expected in fingerprints["source_files_sha256"].items():
        if sha256(root/name, source=True) != expected:
            mismatches.append("code:"+name)
    for name, expected in fingerprints["input_files_sha256"].items():
        if name == "lore_lookup": path = lookup
        elif name == "statement_cache": path = cache
        elif name == "official_folds": path = root/"data/raw/hergepred/dis_gene_cv10.json"
        elif name.startswith("biological_views/"): path = root/"data/processed/hergepred"/name
        else: path = root/"data/processed"/name
        if sha256(path) != expected:
            mismatches.append("input:"+name)
    current_runtime = runtime()
    for name, expected in fingerprints["runtime_versions"].items():
        if current_runtime.get(name) != expected:
            mismatches.append(f"runtime:{name} archived={expected} current={current_runtime.get(name)}")
    if mismatches:
        raise ValueError("Reference environment/input mismatch: "+"; ".join(mismatches))
    source_files = {"manifest.json": sha256(source/"manifest.json"), "summary.json": sha256(source/"summary.json")}
    source_folds = {r["fold"]: r for r in summary["fold_reports"]}
    if sorted(source_folds) != list(range(1, 11)):
        raise ValueError("Missing or duplicate source fold identity")
    for fold in range(1, 11):
        folder = source/f"fold_{fold:02d}"/"retain_100"
        result, state = read_json(folder/"result.json"), read_json(folder/"training_state.json")
        if (result != source_folds[fold]["conditions"]["retain_100"] or result["training"] != state
                or state["contract_sha256"] != manifest["contract_sha256"] or state["fold"] != fold
                or result.get("status") != "complete"):
            raise ValueError(f"fold {fold}: source summaries/history disagree")
        expected_files = {"disease_ranks.jsonl": result["disease_ranks_sha256"],
                          "calibration_inputs.npz": state["inputs"]["snapshot_sha256"],
                          **{name+".joblib": entry["sha256"] for name, entry in state["models"].items()}}
        for name, expected in expected_files.items():
            actual = sha256(folder/name)
            if actual != expected:
                raise ValueError(f"fold {fold}: corrupted source artifact {name}")
            source_files[f"fold_{fold:02d}/retain_100/{name}"] = actual
        for name in ("training_state.json", "result.json"):
            source_files[f"fold_{fold:02d}/retain_100/{name}"] = sha256(folder/name)
    return {"source": str(source), "root": str(root), "lookup": str(lookup), "cache": str(cache),
            "original_contract": c, "source_files_sha256": source_files,
            "runtime": current_runtime, "source_contract_sha256": manifest["contract_sha256"],
            "source_full_AP": statistics.mean(source_folds[f]["conditions"]["retain_100"]["settings"]["full"]["all"]["AP"] for f in range(1, 11))}


def load_calibration(folder, seed):
    import numpy as np
    from .fusion import balance_train_indices
    from .rank256_experiments import array_sha256
    from .sirer_evidence_audit import summary_features
    state = read_json(folder/"training_state.json")
    if sha256(folder/"calibration_inputs.npz") != state["inputs"]["snapshot_sha256"]:
        raise ValueError("Calibration archive changed after inspection")
    with np.load(folder/"calibration_inputs.npz", allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in payload.files}
    if set(arrays) != set(state["inputs"]["array_hashes"]) or any(
            array_sha256(arrays[name]) != h for name, h in state["inputs"]["array_hashes"].items()):
        raise ValueError("Archived calibration arrays differ from their source fingerprints")
    x, y, balanced = arrays["features"], arrays["labels"], arrays["balanced_indices"]
    if not np.array_equal(x[:, 23:], summary_features(arrays["counts"])):
        raise ValueError("Statement attributes no longer match the original counts")
    expected = balance_train_indices(np.arange(len(y), dtype=np.int64), y, seed+3001+97)
    if not np.array_equal(balanced, expected):
        raise ValueError("Original positive balancing indices differ")
    if array_sha256(x) != state["models"]["full"]["training_features_sha256"]:
        raise ValueError("The reference full model did not train on this calibration input")
    return select_control(x), y, balanced, arrays


def train_control(folder, target, seed, params, contract_sha, smoke):
    import joblib
    import numpy as np
    from .fusion import _base_models
    from .rank256_experiments import array_sha256
    x, y, balanced, arrays = load_calibration(folder, seed)
    effective = {**params, "early_stopping": False}
    if smoke: effective["max_iter"] = 2
    identity = {"contract_sha256": contract_sha, "columns": list(COLUMNS), "model_seed": seed+3001,
                "params": effective, "training_features_sha256": array_sha256(x),
                "labels_sha256": array_sha256(y), "balanced_indices_sha256": array_sha256(balanced),
                "source_calibration_sha256": sha256(folder/"calibration_inputs.npz")}
    state_path, model_path = target/"training_state.json", target/(CONTROL+".joblib")
    if state_path.exists():
        state = read_json(state_path)
        if (state["identity"] != identity or sha256(model_path) != state["model_sha256"]
                or sha256(target/"control_inputs.npz") != state["control_inputs_sha256"]):
            raise ValueError("Saved control model/training identity differs")
        return joblib.load(model_path), state
    model = _base_models(seed+3001, fast=True)["histogram_boosting"]
    model.set_params(**effective)
    print(f"training={CONTROL} width=14 iterations={effective['max_iter']} seed={seed+3001}", flush=True)
    model.fit(x[balanced], y[balanced])
    temp = model_path.with_suffix(".joblib.tmp")
    joblib.dump(model, temp, compress=3); temp.replace(model_path)
    temp = target/"control_inputs.npz.tmp"
    with temp.open("wb") as stream:
        np.savez_compressed(stream, features=x, labels=y, balanced_indices=balanced,
                            genes=arrays["genes"], diseases=arrays["diseases"], columns=np.array(COLUMNS))
    temp.replace(target/"control_inputs.npz")
    state = {"identity": identity, "model_sha256": sha256(model_path), "input_width": 14,
             "control_inputs_sha256": sha256(target/"control_inputs.npz")}
    write_json(state_path, state)
    return model, state


def init_worker(inspection, threads):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from .data import load_processed
    from .features import load_biological_views
    from .sirer_evidence_audit import load_statement_cache
    from .splits import load_hergepred_folds
    root = Path(inspection["root"])
    with threadpool_limits(limits=threads):
        data = load_processed(root/"data/processed/hergepred")
        with np.load(inspection["lookup"], allow_pickle=False) as payload:
            keys = np.sort(payload["gene_index"].astype(np.int64)*data.n_diseases+payload["disease_index"])
        statements = load_statement_cache(Path(inspection["cache"]))
        if statements.n_diseases != data.n_diseases or len(statements.gene_degree) != data.n_genes:
            raise ValueError("Statement cache index dimensions differ")
        _CONTEXT.update(data=data, keys=keys, statements=statements,
                        views=load_biological_views(root/"data/processed/hergepred/biological_views"),
                        folds=load_hergepred_folds(root/"data/raw/hergepred/dis_gene_cv10.json", data))


def queries_from_pairs(train, test):
    import numpy as np
    known, relevant = defaultdict(set), defaultdict(set)
    for gene, disease in train: known[int(disease)].add(int(gene))
    for gene, disease in test: relevant[int(disease)].add(int(gene))
    universe = np.unique(train[:, 0])
    return [(d, np.array([g for g in universe if int(g) not in known[d]], dtype=np.int64), targets)
            for d, targets in sorted(relevant.items())]


def evaluate_control(folder, fold, queries, references, score, contract_sha, model_sha, *, checkpoint_every=16):
    """Commit complete disease rows and recover only the verified log prefix."""
    from .rank256_experiments import array_sha256
    identity = {"contract_sha256": contract_sha, "fold": fold, "model_sha256": model_sha,
                "query_signature": digest([(d, array_sha256(g), sorted(t)) for d, g, t in queries])}
    progress_path, log_path = folder/"evaluation.partial.json", folder/"disease_ranks.jsonl"
    state = {"identity": identity, "completed_queries": 0, "log_bytes": 0, "sums": {FULL: {}, CONTROL: {}},
             "candidate_pairs": 0, "structural_replay_queries": 0}
    if progress_path.exists():
        state = read_json(progress_path)
        if state["identity"] != identity or not 0 <= state["completed_queries"] <= len(queries):
            raise ValueError("Evaluation checkpoint belongs to another run/query population")
        if state["structural_replay_queries"] != state["completed_queries"]:
            raise ValueError("Saved structural replay checks are incomplete")
        if state["candidate_pairs"] != sum(len(g) for _, g, _ in queries[:state["completed_queries"]]):
            raise ValueError("Saved candidate-pair count differs from the committed queries")
        if state["completed_queries"] and not state["log_bytes"]:
            raise ValueError("Committed queries have no saved rank-log prefix")
    if state["log_bytes"]:
        if not log_path.is_file() or log_path.stat().st_size < state["log_bytes"]:
            raise ValueError("Evaluation rank log is truncated")
        h = hashlib.sha256()
        with log_path.open("rb") as stream:
            remaining = state["log_bytes"]
            while remaining:
                block = stream.read(min(1048576, remaining)); h.update(block); remaining -= len(block)
        if h.hexdigest() != state["log_sha256"]:
            raise ValueError("Committed rank-log prefix has changed")
        checked_sums = {s: defaultdict(float) for s in (FULL, CONTROL)}
        checked = 0
        with log_path.open("rb") as stream:
            while stream.tell() < state["log_bytes"]:
                row = json.loads(stream.readline())
                if checked >= state["completed_queries"]:
                    raise ValueError("Rank-log prefix contains extra committed queries")
                disease, genes, targets = queries[checked]
                ref = references[disease]["full"]
                if (row["fold"] != fold or row["disease"] != disease or not row["structural_replay_exact"]
                        or set(row["settings"]) != {FULL, CONTROL} or row["metadata"] != ref["metadata"]
                        or row["settings"][FULL] != {k:ref[k] for k in ("candidate_count", "positive_ranks")}):
                    raise ValueError("Committed rank record differs from its frozen query reference")
                for setting, block in row["settings"].items():
                    if block["candidate_count"] != len(genes) or set(block["positive_ranks"]) != set(map(str, targets)):
                        raise ValueError("Committed control ranks have different candidates or positives")
                    for metric, value in block_metrics(block).items():checked_sums[setting][metric] += value
                checked += 1
        if checked != state["completed_queries"] or any(
                set(checked_sums[s]) != set(state["sums"][s]) or any(abs(v-state["sums"][s][m]) > 2e-12 for m,v in checked_sums[s].items())
                for s in (FULL, CONTROL)):
            raise ValueError("Checkpoint metric sums differ from their saved positive ranks")
    with log_path.open("r+b" if log_path.exists() else "w+b") as stream:
        stream.truncate(state["log_bytes"]); stream.seek(state["log_bytes"])
        for i in range(state["completed_queries"], len(queries)):
            disease, genes, targets = queries[i]
            ref = references[disease]
            control_scores, structure_scores, metadata = score(disease, genes, targets)
            replay = rank_block(structure_scores, genes, targets)
            expected = {k: ref["structure"][k] for k in ("candidate_count", "positive_ranks")}
            if replay != expected:
                write_json(folder/"STRUCTURAL_REPLAY_MISMATCH.json", {"fold": fold, "disease": disease,
                           "expected": expected, "actual": replay})
                raise ValueError(f"fold {fold}, disease {disease}: frozen structural ranks differ; source results retained")
            if metadata != ref["full"]["metadata"]:
                raise ValueError(f"fold {fold}, disease {disease}: literature/statement coverage metadata differs")
            full = {k: ref["full"][k] for k in ("candidate_count", "positive_ranks")}
            if full["candidate_count"] != len(genes) or set(full["positive_ranks"]) != set(map(str, targets)):
                raise ValueError("The full reference uses different candidate/test-positive sets")
            blocks = {FULL: full, CONTROL: rank_block(control_scores, genes, targets)}
            row = {"fold": fold, "disease": disease, "metadata": metadata, "settings": blocks,
                   "structural_replay_exact": True}
            for setting, block in blocks.items():
                for metric, value in block_metrics(block).items():
                    state["sums"][setting][metric] = state["sums"][setting].get(metric, 0.0)+value
            stream.write((json.dumps(row, sort_keys=True)+"\n").encode("utf-8"))
            state["completed_queries"] = state["structural_replay_queries"] = i+1
            state["candidate_pairs"] += len(genes)
            if (i+1) % checkpoint_every == 0 or i+1 == len(queries):
                stream.flush(); os.fsync(stream.fileno()); state["log_bytes"] = stream.tell()
                state["log_sha256"] = sha256(log_path); write_json(progress_path, state)
                print(f"fold={fold} evaluated={i+1}/{len(queries)} structural_replay=exact", flush=True)
    return {"macro": {s: {m: value/len(queries) for m, value in sums.items()} for s, sums in state["sums"].items()},
            "evaluated_diseases": len(queries), "candidate_pairs": state["candidate_pairs"],
            "structural_replay_queries": state["structural_replay_queries"], "ranks_sha256": sha256(log_path)}


def run_fold(fold, inspection, output, contract, contract_sha, checkpoint_every):
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits
    from .rank256_sirer import RAW_COLUMNS
    from .sirer_evidence_audit import summary_features
    from .splits import pairs_to_matrix
    from .v5_features import build_final21_scorer
    source = Path(inspection["source"])/f"fold_{fold:02d}"/"retain_100"
    target = Path(output)/f"fold_{fold:02d}"
    target.mkdir(parents=True, exist_ok=True)
    result_path = target/"result.json"
    if result_path.exists():
        result = read_json(result_path)
        validate_completed(result, target, contract_sha)
        return result
    with threadpool_limits(limits=contract["threads"]):
        original = inspection["original_contract"]
        source_result = read_json(source/"result.json")
        references = reference_records(source, fold)
        train, test, _ = _CONTEXT["folds"][fold-1]
        queries = queries_from_pairs(train, test)
        if ([d for d, _, _ in queries] != sorted(references) or len(queries) != source_result["queries"]
                or sum(len(g) for _, g, _ in queries) != source_result["candidate_pairs"]):
            raise ValueError("Reconstructed query population differs from the archived full run")
        seed = original["seed"]+fold-1
        train_degree = np.bincount(train[:, 1], minlength=_CONTEXT["data"].n_diseases)
        params = source_result["training"]["models"]["full"]["params"]
        model, training = train_control(source, target, seed, params, contract_sha, contract["smoke"])
        structure = joblib.load(source/"structure.joblib")
        if contract["smoke"]: queries = queries[:4]
        print(f"fold={fold} rebuilding_original_outer_train_graph no_PCA_fit_or_transform", flush=True)
        scorer = build_final21_scorer(pairs_to_matrix(train, _CONTEXT["data"].association.shape), _CONTEXT["views"],
                                      matrix_rank=original["matrix_rank"], hypergraph_rank=original["hypergraph_rank"], seed=seed)

        def score(disease, genes, targets):
            disease_ids = np.full(len(genes), disease, dtype=np.int64)
            counts = _CONTEXT["statements"].lookup(genes, disease_ids)
            raw = scorer.pair_features(np.column_stack((genes, disease_ids)))
            structural = np.ascontiguousarray(raw[:, RAW_COLUMNS], dtype=np.float32)
            covered = coverage_lookup(_CONTEXT["keys"], _CONTEXT["data"].n_diseases, genes, disease_ids)
            x = np.ascontiguousarray(np.column_stack((structural, covered, summary_features(counts))), dtype=np.float32)
            meta = {"original_train_degree": int(train_degree[disease]),
                    "retained_train_degree": int(train_degree[disease]),
                    "vector_coverage": float(np.mean(covered)), "statement_coverage": float(np.mean(counts[:, 0] > 0))}
            values = model.predict_proba(x)[:, 1].astype(np.float32)
            reference = structure.predict_proba(structural)[:, 1].astype(np.float32)
            scorer.clear_path_cache()
            return values, reference, meta

        evaluation = evaluate_control(target, fold, queries, references, score, contract_sha,
                                      training["model_sha256"], checkpoint_every=checkpoint_every)
        if not contract["smoke"]:
            old = source_result["settings"]["full"]["all"]
            if any(abs(evaluation["macro"][FULL][m]-v) > 2e-12 for m, v in old.items()):
                raise ValueError("Imported full-model ranks disagree with the source macro metrics")
            # Copy the old numbers verbatim; NDCG is computed from the same frozen ranks.
            evaluation["macro"][FULL].update(old)
        result = {"version": VERSION, "status": "complete", "contract_sha256": contract_sha, "fold": fold,
                  "smoke": contract["smoke"], "training": training, **evaluation,
                  "reference": {"source": str(source), "full_model_sha256": source_result["training"]["models"]["full"]["sha256"],
                                "ranks_sha256": source_result["disease_ranks_sha256"]}}
        write_json(result_path, result)
        print(f"fold={fold} complete control_AP={result['macro'][CONTROL]['AP']:.6f}", flush=True)
        return result


def validate_completed(result, folder, contract_sha):
    if (result.get("version") != VERSION or result.get("status") != "complete"
            or result.get("contract_sha256") != contract_sha or result["structural_replay_queries"] != result["evaluated_diseases"]
            or result["training"]["identity"]["contract_sha256"] != contract_sha
            or result["training"]["input_width"] != 14
            or read_json(folder/"training_state.json") != result["training"]
            or sha256(folder/"disease_ranks.jsonl") != result["ranks_sha256"]
            or sha256(folder/(CONTROL+".joblib")) != result["training"]["model_sha256"]
            or sha256(folder/"control_inputs.npz") != result["training"]["control_inputs_sha256"]):
        raise ValueError("Completed control fold has changed or is incomplete")


def summarize(reports, output, contract_sha, requested_folds, smoke):
    reports = sorted(reports, key=lambda r: r["fold"])
    if len({r["fold"] for r in reports}) != len(reports):
        raise ValueError("Duplicate fold reports")
    settings = {}
    for name in (FULL, CONTROL):
        settings[name] = {}
        for metric in reports[0]["macro"][name] if reports else ():
            values = [r["macro"][name][metric] for r in reports]
            settings[name][metric] = {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values)>1 else 0.0,
                                      "fold_values": values}
    differences = {}
    for metric in settings[FULL]:
        values = [r["macro"][FULL][metric]-r["macro"][CONTROL][metric] for r in reports]
        differences[metric] = {"mean": statistics.mean(values), "fold_values": values}
    result = {"version": VERSION, "contract_sha256": contract_sha, "smoke": smoke,
              "status": "complete" if len(reports) == requested_folds else "partial", "requested_folds": requested_folds,
              "folds_completed": len(reports), "completed_fold_ids": [r["fold"] for r in reports],
              "official_tenfold_complete": not smoke and [r["fold"] for r in reports] == list(range(1, 11)),
              "summary": settings, "full_minus_control": differences, "fold_reports": reports,
              "selection_policy": "Fixed diagnostic contrast; never replace the main model using test results"}
    write_json(Path(output)/"summary.json", result)
    return result


def validate_output(root, source, output):
    root, source, output = map(lambda p: Path(p).resolve(), (root, source, output))
    results = root/"results"
    if (output == results or not output.is_relative_to(results) or output == source
            or output.is_relative_to(source) or source.is_relative_to(output)):
        raise ValueError("Use a dedicated new results directory outside the source archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT/"results/rank256_sparsity_study")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lore-lookup", type=Path, default=ROOT/"data/processed/lore/pair_embedding_lookup.npz")
    parser.add_argument("--statement-cache", type=Path, default=ROOT/"data/processed/lore/sirer_statement_cache.npz")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.folds <= 10 or min(args.workers, args.threads, args.checkpoint_every) < 1:
        parser.error("Invalid fold count or CPU settings")
    if args.smoke: args.folds = args.workers = 1
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    print("checking_frozen_source_models_inputs_and_runtime", flush=True)
    try:
        inspection = inspect_source(ROOT, args.source_dir, args.lore_lookup, args.statement_cache)
        if args.threads != inspection["original_contract"]["threads"]:
            raise ValueError("Keep --threads equal to the original reference run (4)")
        if args.check_only:
            print(f"ready=10/10 source_AP={inspection['source_full_AP']:.6f} reference=frozen_ranks new_training=14_columns_only no_PCA_required", flush=True)
            return
        output = (args.output_dir or ROOT/"results"/(("smoke_" if args.smoke else "")+"rank256_pca_coverage_control")).resolve()
        validate_output(ROOT, args.source_dir, output)
        own_files = [Path(__file__), ROOT/"run_py/81_run_rank256_pca_coverage_control.py", ROOT/"src/mfgh_gda/ndcg_postprocess.py"]
        contract = {"version": VERSION, "columns": list(COLUMNS), "smoke": args.smoke, "threads": args.threads,
                    "reference_source_files_sha256": inspection["source_files_sha256"],
                    "source_contract_sha256": inspection["source_contract_sha256"], "runtime": inspection["runtime"],
                    "new_code_sha256": {p.relative_to(ROOT).as_posix(): sha256(p, source=True) for p in own_files}}
        contract_sha = digest(contract)
        from .sirer_parameter_sensitivity import exclusive_run_lock
        output.mkdir(parents=True, exist_ok=True)
        with exclusive_run_lock(output):
            path = output/"manifest.json"
            if path.exists():
                old = read_json(path)
                if old["contract"] != contract or old["contract_sha256"] != contract_sha or old["folds_requested"] > args.folds:
                    raise ValueError("Incompatible run; preserve results and choose a new --output-dir")
            elif any(p.name != ".run.lock" for p in output.iterdir()):
                raise ValueError("Nonempty output lacks a recognized manifest")
            write_json(path, {"contract": contract, "contract_sha256": contract_sha, "folds_requested": args.folds,
                              "source_dir": str(args.source_dir.resolve()), "lookup": str(args.lore_lookup.resolve()),
                              "statement_cache": str(args.statement_cache.resolve())})
            reports = []
            for fold in range(1, args.folds+1):
                folder = output/f"fold_{fold:02d}"
                if (folder/"result.json").is_file():
                    result = read_json(folder/"result.json"); validate_completed(result, folder, contract_sha); reports.append(result)
            done = {r["fold"] for r in reports}
            pending = [f for f in range(1, args.folds+1) if f not in done]
            summarize(reports, output, contract_sha, args.folds, args.smoke)
            print(f"device=cpu workers={args.workers} threads={args.threads} pending={pending}", flush=True)
            def accept(result):
                reports.append(result); summarize(reports, output, contract_sha, args.folds, args.smoke)
                print(f"completed_folds={len(reports)}/{args.folds}", flush=True)
            if pending and args.workers == 1:
                init_worker(inspection, args.threads)
                for fold in pending: accept(run_fold(fold, inspection, output, contract, contract_sha, args.checkpoint_every))
            elif pending:
                from concurrent.futures import ProcessPoolExecutor, as_completed
                with ProcessPoolExecutor(max_workers=min(args.workers, len(pending)), mp_context=multiprocessing.get_context("spawn"),
                                         initializer=init_worker, initargs=(inspection, args.threads)) as pool:
                    futures = [pool.submit(run_fold, f, inspection, output, contract, contract_sha, args.checkpoint_every) for f in pending]
                    for future in as_completed(futures): accept(future.result())
            print(f"saved={output/'summary.json'}", flush=True)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"Coverage control stopped: {exc}\n")


if __name__ == "__main__":
    main()
