"""NDCG@10 only for frozen trees; recover committed ranks without other metrics."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path

from .ndcg_postprocess import ndcg_from_positive_ranks, read_json, sha256
from .ndcg_supplement import atomic_json, digest, positive_rank_block, queries_from_fold

VERSION = "frozen-tree-ndcg-only-v1"
LEGACY_ENTRY_HASHES = {
    "09c4f530316a1b379fba230ba5dd7c526113f83a5ed050c03142f14fb6f75874",
    "d01b49e02dd3dd1ff5d6fe841cc362d5c172c6e4ee2ae18c48900950ea3994f8",
}


def inspect_recovery(root, directory, inspection, runtime, ks):
    """Bind recovered ranks to the old frozen-tree run, never to a baseline run."""
    root, directory = Path(root), Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    saved = read_json(manifest_path)
    contract = saved["contract"]
    if digest(contract) != saved["contract_sha256"] or contract.get("task") != "frozen_tree_ndcg":
        raise ValueError("Recovery requires a valid predecessor 75 frozen-tree manifest")
    if contract["archive"] != inspection or contract["ks"] != list(ks):
        raise ValueError("Recovery archive/settings/models/inputs or K differ from this run")
    if contract["runtime"] != runtime:
        raise ValueError("Recovery numerical environment changed; use the same interpreter as the interrupted 75 run")
    sources = contract["evaluator_sha256"]
    if sources.get("run_py/75_supplement_tree_ndcg.py") not in LEGACY_ENTRY_HASHES:
        raise ValueError("Unrecognized predecessor 75 version; preserve its files for source verification")
    for relative in ("src/mfgh_gda/ndcg_tree_inference.py", "src/mfgh_gda/ndcg_supplement.py",
                     "src/mfgh_gda/ndcg_postprocess.py"):
        if sources.get(relative) != sha256(root / relative):
            raise ValueError(f"Recovery inference/metric dependency differs: {relative}")
    return dict(directory=str(directory), manifest_sha256=sha256(manifest_path),
                contract_sha256=saved["contract_sha256"])


def query_identity(contract_sha, fold, queries, settings, model_sha):
    return dict(contract_sha256=contract_sha, fold=fold, settings=list(settings), ks=[10],
                query_signature=digest([(int(d), len(g), sorted(map(int, r))) for d, g, r in queries]),
                model_identity=digest(model_sha), metric_policy="NDCG@10_ONLY")


def initial_state(identity):
    return dict(identity=identity, completed_queries=0, candidate_pairs=0, log_bytes=0,
                sums={name: {"NDCG@10": 0.0} for name in identity["settings"]})


def validate_state(folder, state, identity, queries):
    if state["identity"] != identity:
        raise ValueError("NDCG-only checkpoint identity differs")
    count = state["completed_queries"]
    if type(count) is not int or not 0 <= count <= len(queries):
        raise ValueError("Invalid NDCG-only completed query count")
    if state["candidate_pairs"] != sum(len(g) for _, g, _ in queries[:count]):
        raise ValueError("NDCG-only candidate count differs")
    if set(state["sums"]) != set(identity["settings"]):
        raise ValueError("NDCG-only checkpoint settings differ")
    for values in state["sums"].values():
        if set(values) != {"NDCG@10"} or not math.isfinite(values["NDCG@10"]) or not 0 <= values["NDCG@10"] <= count + 1e-10:
            raise ValueError("Invalid NDCG-only sums")
    size = state["log_bytes"]
    if type(size) is not int or size < 0:
        raise ValueError("Invalid NDCG-only log byte count")
    log = Path(folder) / "disease_ranks.jsonl"
    if size:
        if not log.is_file() or log.stat().st_size < size:
            raise ValueError("NDCG-only rank log is shorter than its checkpoint")
        checksum = hashlib.sha256()
        with log.open("rb") as stream:
            remaining = size
            while remaining:
                data = stream.read(min(remaining, 1048576))
                checksum.update(data)
                remaining -= len(data)
        if checksum.hexdigest() != state["log_sha256"]:
            raise ValueError("NDCG-only rank prefix checksum differs")
    elif count or state["candidate_pairs"]:
        raise ValueError("Nonempty NDCG-only checkpoint has no committed log")


def recover_prefix(source, destination, recovery, identity, queries):
    """Copy verified committed rows; recompute only their NDCG, never AP etc."""
    source, destination = Path(source), Path(destination)
    checkpoint = source / "evaluation.partial.json"
    if not checkpoint.is_file():
        if (source / "result.json").exists() or (source / "disease_ranks.jsonl").exists():
            raise ValueError("Predecessor artifacts lack their committed checkpoint")
        return False
    old = read_json(checkpoint)
    previous = old["identity"]
    if (previous["contract_sha256"] != recovery["contract_sha256"]
            or any(previous[k] != identity[k] for k in ("fold", "query_signature", "settings", "ks"))
            or previous.get("model_identity") is not None):
        raise ValueError("Predecessor fold/query/settings identity differs")
    count, byte_count = old["completed_queries"], old["log_bytes"]
    if type(count) is not int or not 0 <= count <= len(queries) or type(byte_count) is not int or byte_count < 0:
        raise ValueError("Invalid predecessor checkpoint extent")
    if not count:
        if byte_count or old["candidate_pairs"]:
            raise ValueError("Invalid empty predecessor checkpoint")
        return False
    if old["candidate_pairs"] != sum(len(g) for _, g, _ in queries[:count]):
        raise ValueError("Predecessor candidate population differs")
    settings = identity["settings"]
    if set(old["sums"]) != set(settings):
        raise ValueError("Predecessor setting sums differ")
    for name in ("evaluation.partial.json", "result.json"):
        if (destination / name).exists():
            raise ValueError("Recovery destination already contains evaluation artifacts")
    state = initial_state(identity)
    checksum = hashlib.sha256()
    read_bytes = 0
    temporary = destination / "recovered_ranks.tmp"
    with (source / "disease_ranks.jsonl").open("rb") as original, temporary.open("wb") as copied:
        for disease, genes, relevant in queries[:count]:
            for name in settings:
                line = original.readline()
                read_bytes += len(line)
                if not line.endswith(b"\n") or read_bytes > byte_count:
                    raise ValueError("Predecessor checkpoint cuts through a rank record")
                row = json.loads(line)
                if (row["fold"] != identity["fold"] or row["disease"] != int(disease)
                        or row["setting"] != name or row["candidate_count"] != len(genes)
                        or set(row["positive_ranks"]) != set(map(str, relevant))):
                    raise ValueError("Predecessor saved ranks differ from the official query")
                value = ndcg_from_positive_ranks(len(genes), row["positive_ranks"], (10,))["NDCG@10"]
                state["sums"][name]["NDCG@10"] += value
                checksum.update(line)
                copied.write(line)
        copied.flush()
        os.fsync(copied.fileno())
    if read_bytes != byte_count or checksum.hexdigest() != old["log_sha256"]:
        raise ValueError("Predecessor committed rank prefix checksum differs")
    for name in settings:
        if not math.isclose(state["sums"][name]["NDCG@10"], old["sums"][name]["NDCG@10"],
                            rel_tol=1e-12, abs_tol=2e-10):
            raise ValueError("Predecessor stored NDCG disagrees with its saved ranks")
    if (source / "result.json").exists():
        complete = read_json(source / "result.json")
        if (complete["identity"] != previous or complete.get("status") != "complete"
                or count != len(queries) or complete["ranks_sha256"] != old["log_sha256"]
                or complete["ranks_sha256"] != sha256(source / "disease_ranks.jsonl")):
            raise ValueError("Predecessor completed result differs from its checkpoint")
    state.update(completed_queries=count, candidate_pairs=old["candidate_pairs"], log_bytes=byte_count,
                 log_sha256=old["log_sha256"], recovery=dict(**recovery, fold_directory=str(source.resolve()),
                 checkpoint_sha256=sha256(checkpoint), recovered_queries=count,
                 rank_prefix_sha256=old["log_sha256"]))
    mismatch = source / "REFERENCE_MISMATCH.json"
    if mismatch.is_file():
        state["recovery"].update(predecessor_reference_mismatch_sha256=sha256(mismatch),
                                predecessor_reference_mismatch=read_json(mismatch))
    existing_log = destination / "disease_ranks.jsonl"
    if existing_log.exists() and sha256(existing_log) != checksum.hexdigest():
        raise ValueError("Orphan destination rank log differs; preserve it and choose another output")
    temporary.replace(destination / "disease_ranks.jsonl")
    atomic_json(destination / "evaluation.partial.json", state)
    print(f'fold={identity["fold"]} recovered_queries={count}/{len(queries)} NDCG_only no_rescoring', flush=True)
    return True


def prepare_checkpoint(folder, identity, queries, recovery=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if recovery is not None and not any((folder / name).exists() for name in
                                       ("evaluation.partial.json", "result.json")):
        recover_prefix(Path(recovery["directory"]) / f'fold_{identity["fold"]:02d}',
                       folder, recovery, identity, queries)
    state = read_json(folder / "evaluation.partial.json") if (folder / "evaluation.partial.json").exists() else initial_state(identity)
    validate_state(folder, state, identity, queries)
    return state


def evaluate_only(folder, identity, queries, score_query, checkpoint_every=25, recovery=None, metadata=None):
    folder = Path(folder)
    state = prepare_checkpoint(folder, identity, queries, recovery)
    log = folder / "disease_ranks.jsonl"
    completed = folder / "result.json"
    if completed.is_file():
        result = read_json(completed)
        if (result["identity"] != identity or result.get("status") != "complete"
                or result.get("version") != VERSION
                or state["completed_queries"] != len(queries) or not log.is_file()
                or result["ranks_sha256"] != sha256(log)
                or result["evaluated_diseases"] != len(queries)
                or result["candidate_pairs"] != state["candidate_pairs"]
                or set(result["macro"]) != set(identity["settings"])
                or any(set(row) != {"NDCG@10"} for row in result["macro"].values())
                or any(row["NDCG@10"] != state["sums"][name]["NDCG@10"] / len(queries)
                       for name, row in result["macro"].items())
                or result.get("original_metrics_recalculated") is not False
                or result.get("tree_training_performed") is not False
                or result.get("pair_with_original_metrics") is not False):
            raise ValueError("Completed NDCG-only result differs from its inputs")
        return result
    if not queries:
        raise ValueError("No NDCG evaluation diseases")
    with log.open("r+b" if log.exists() else "w+b") as stream:
        stream.truncate(state["log_bytes"])
        stream.seek(state["log_bytes"])
        for index in range(state["completed_queries"], len(queries)):
            disease, genes, relevant = queries[index]
            seen = []
            for name, scores in score_query(disease, genes, relevant):
                if name not in identity["settings"] or name in seen:
                    raise ValueError("Unexpected/duplicate NDCG-only setting")
                seen.append(name)
                block = positive_rank_block(scores, genes, relevant)
                value = ndcg_from_positive_ranks(len(genes), block["positive_ranks"], (10,))["NDCG@10"]
                state["sums"][name]["NDCG@10"] += value
                row = dict(**block, fold=identity["fold"], disease=int(disease), setting=name)
                stream.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
            if seen != identity["settings"]:
                raise ValueError("Missing or reordered NDCG-only settings")
            state["completed_queries"] = index + 1
            state["candidate_pairs"] += len(genes)
            if (index + 1) % checkpoint_every == 0 or index + 1 == len(queries):
                stream.flush()
                os.fsync(stream.fileno())
                state.update(log_bytes=stream.tell(), log_sha256=sha256(log))
                atomic_json(folder / "evaluation.partial.json", state)
                print(f'fold={identity["fold"]} evaluated={index+1}/{len(queries)} metric=NDCG@10_only', flush=True)
    result = dict(version=VERSION, identity=identity, fold=identity["fold"], status="complete",
                  evaluated_diseases=len(queries), candidate_pairs=state["candidate_pairs"],
                  macro={name: {"NDCG@10": row["NDCG@10"] / len(queries)} for name, row in state["sums"].items()},
                  ranks_sha256=sha256(log), recovery=state.get("recovery"), model_metadata=metadata or {},
                  original_metrics_recalculated=False, tree_training_performed=False,
                  original_prediction_identity_confirmed=False, pair_with_original_metrics=False,
                  run_kind="FROZEN_MODEL_NDCG_ONLY_REEVALUATION")
    atomic_json(completed, result)
    return result


def summarize_only(output, contract_sha, reports, requested_folds, *, run_kind="FROZEN_MODEL_NDCG_ONLY_REEVALUATION"):
    from .ndcg_supplement import summarize_output
    result = summarize_output(output, contract_sha, reports, requested_folds, run_kind=run_kind)
    result.update(final_metrics=["NDCG@10"], original_metrics_recalculated=False,
                  tree_training_performed=False, original_prediction_identity_confirmed=False,
                  pair_with_original_metrics=False)
    atomic_json(Path(output) / "summary.json", result)
    return result


def run_fold_only(fold, inspection, output, contract_sha, ks, checkpoint_every, recovery=None):
    """Recover complete folds before loading a tree, PCA or structural scorer."""
    if tuple(ks) != (10,):
        raise ValueError("This entry computes only NDCG@10")
    import joblib
    import numpy as np
    from .ndcg_tree_inference import _CONTEXT, verified_fold_pca
    from .rank256_sirer import sirer_input
    from .splits import pairs_to_matrix
    from .v5_features import build_final21_scorer
    archive = Path(inspection["archive"])
    original = read_json(archive / f"fold_{fold:02d}" / "result.json")
    train, test, _ = _CONTEXT["folds"][fold - 1]
    queries = queries_from_fold(train, test)
    if len(queries) != original["evaluated_diseases"] or sum(len(g) for _, g, _ in queries) != original["candidate_pairs"]:
        raise ValueError("Official query or candidate population differs from the frozen experiment")
    model_sha = {name: inspection["model_sha256"][f"{fold}/{name}"] for name in inspection["settings"]}
    identity = query_identity(contract_sha, fold, queries, inspection["settings"], model_sha)
    folder = Path(output) / f"fold_{fold:02d}"
    state = prepare_checkpoint(folder, identity, queries, recovery)
    if state["completed_queries"] == len(queries):
        def forbidden(*args):
            raise AssertionError("A complete recovered ranking must never be scored again")
        return evaluate_only(folder, identity, queries, forbidden, checkpoint_every, metadata={"models": model_sha})
    models = {}
    for name in inspection["settings"]:
        path = archive / f"fold_{fold:02d}" / f"{name}.joblib"
        if sha256(path) != model_sha[name]:
            raise ValueError("Frozen tree changed after inspection")
        models[name] = joblib.load(path)
    pca = verified_fold_pca(fold, inspection, output)
    contract = inspection["original_contract"]
    print(f"fold={fold} PCA_verified rebuilding_outer_train_graph NDCG_only", flush=True)
    scorer = build_final21_scorer(pairs_to_matrix(train, _CONTEXT["data"].association.shape),
                                 _CONTEXT["views"], matrix_rank=contract["matrix_rank"],
                                 hypergraph_rank=contract["hypergraph_rank"], seed=contract["seed"] + fold - 1)
    definitions = {row["setting_id"]: row for row in contract["grid"]}

    def score(disease, genes, relevant):
        pairs = np.column_stack((genes, np.full(len(genes), disease, dtype=np.int64)))
        counts = _CONTEXT["statements"].lookup(genes, pairs[:, 1])
        _, features = sirer_input(scorer.pair_features(pairs), _CONTEXT["lookup"].transform(genes, pairs[:, 1]), counts)
        for name in inspection["settings"]:
            removed = set(definitions[name]["removed_columns"])
            columns = [i for i in range(30) if i not in removed]
            values = np.ascontiguousarray(features[:, columns], dtype=np.float32)
            yield name, models[name].predict_proba(values)[:, 1].astype(np.float32)
        scorer.clear_path_cache()

    result = evaluate_only(folder, identity, queries, score, checkpoint_every,
                           metadata={"models": model_sha, "pca": pca})
    del models, scorer
    gc.collect()
    return result
