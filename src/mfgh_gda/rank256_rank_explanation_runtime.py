"""Additional rank-focused explanations, preserving the completed 79 archive."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .rank256_explainability import (GROUPS, atomic_json, digest, explain_snapshot, load_arrays,
                                    read_json, save_arrays, sha256, validate_additivity, validate_output, write_csv)
from .rank256_rank_explanation import VERSION, ATTRIBUTE_DEFINITIONS, contrast_records, make_query_plan, remap_plan, summarize_records


def inspect_source(root, args):
    """Only hashes, metadata and saved arrays. No models, PCA or SHAP executed."""
    from .rank256_explainability_runtime import preflight
    root, source = Path(root).resolve(), Path(args.source_dir).resolve()
    validate_output(root, args.output_dir, [source])
    manifest = read_json(source / "manifest.json")
    original = manifest["contract"]
    if (digest(original) != manifest["contract_sha256"] or original.get("smoke")
            or original.get("version") != "rank256-frozen-explainability-v1"
            or original.get("perturbation") != "tree_path_dependent"):
        raise ValueError("Require the original complete non-smoke 79 explanation archive")
    for name, expected in original["implementation_sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Original 79 implementation changed: {name}")
    # Validate the original model/input/positive-rank lineage using the read-only
    # 79 preflight, without changing its source or any of its output directories.
    options = SimpleNamespace(mode="global", threads=args.threads, output_dir=args.output_dir,
        archive_dir=root / "results/rank256_layered_ablation_all",
        reference_dir=root / "results/rank256_semantic_study",
        case_archive=root / "results/rank256_final_unknown_rankings",
        case_materials=root / "results/rank256_melgene_case_study")
    current = preflight(root, options)
    if (current["inspection"]["model_sha256"] != original["source"]["inspection"]["model_sha256"]
            or current["inspection"]["source_manifest_sha256"] != original["source"]["inspection"]["source_manifest_sha256"]
            or current["inspection"]["source_summary_sha256"] != original["source"]["inspection"]["source_summary_sha256"]):
        raise ValueError("Current frozen classifiers differ from the completed 79 experiment")
    if current["runtime"].get("shap") != original["source"]["runtime"].get("shap"):
        raise ValueError("Use the same SHAP version as 79 for these additive score differences")
    folds, uniform_rows, uniform_positives = {}, 0, 0
    for fold in range(1, 11):
        folder = source / f"global/fold_{fold:02d}"
        meta = read_json(folder / "inputs.json")
        identity = meta["identity"]
        result = read_json(folder / "result.json")
        if (identity["contract_sha256"] != manifest["contract_sha256"] or result["status"] != "complete"
                or identity.get("fold") != fold or result.get("identity") != identity
                or identity.get("model_sha256") != current["inspection"]["model_sha256"][f"{fold}/anchor"]):
            raise ValueError("Incomplete or mismatched source 79 fold")
        arrays = load_arrays(folder, "inputs", identity)[0]
        smeta = read_json(folder / "attributions.json")
        if (smeta["identity"] != dict(identity, feature_snapshot_sha256=sha256(folder / "inputs.npz"))
                or result["attribution_snapshot_sha256"] != sha256(folder / "attributions.npz")):
            raise ValueError("Original 79 attribution identity differs")
        values = load_arrays(folder, "attributions", smeta["identity"])[0]
        validate_additivity(values["phi"], values["base"][0], values["raw"], values["probability"])
        pca_folder = source / f"pca_cache/fold_{fold:02d}"
        pca_meta = read_json(pca_folder / "verified_pca.json")
        if (pca_meta["identity"] != meta["details"]["pca"]["identity"]
                or pca_meta["pca_file_sha256"] != meta["details"]["pca"]["pca_file_sha256"]
                or sha256(pca_folder / "pca.joblib") != pca_meta["pca_file_sha256"]):
            raise ValueError("Original verified PCA file is absent or changed; 80 never refits PCA")
        if args.diseases_per_fold > len(meta["details"]["selected_diseases"]):
            raise ValueError("Requested disease sample exceeds the original 79 selected diseases")
        rows = arrays["rows"]
        uniform = rows[:, 2] == 0
        uniform_rows += int(uniform.sum())
        uniform_positives += int(np.sum(uniform & (rows[:, 3] == 1)))
        folds[str(fold)] = dict(input_identity=identity, input_meta_sha256=sha256(folder / "inputs.json"),
            source_inputs_sha256=meta["arrays_sha256"], source_attributions_sha256=smeta["arrays_sha256"],
            selected_diseases=meta["details"]["selected_diseases"],
            pca_file=str(pca_folder / "pca.joblib"), pca_file_sha256=pca_meta["pca_file_sha256"],
            pca_identity=pca_meta["identity"])
    return dict(source_directory=str(source), source_contract_sha256=manifest["contract_sha256"],
                source_manifest_sha256=sha256(source / "manifest.json"),
                case_model_sha256=original["source"].get("cases", {}).get("artifact_sha256", {}).get("fitted_rankers.joblib"),
                original_uniform_sample=dict(rows=uniform_rows, heldout_positives=uniform_positives),
                folds=folds, frozen=current, runtime=current["runtime"])


def contract_for(root, args, context):
    implementation = ["run_py/80_explain_rank256_ranking.py", "src/mfgh_gda/rank256_rank_explanation.py",
                      "src/mfgh_gda/rank256_rank_explanation_runtime.py", "src/mfgh_gda/rank256_rank_explanation_plots.py",
                      "src/mfgh_gda/rank256_pca_layout.py",
                      "src/mfgh_gda/ndcg_tree_inference.py", "src/mfgh_gda/ndcg_supplement.py"]
    return dict(version=VERSION, source=context, smoke=args.smoke,
        diseases_per_fold=args.diseases_per_fold, reference_size=args.reference_size,
        reference_repeats=args.reference_repeats, reference_seed=args.seed, k=args.k,
        threads=args.threads, batch_size=args.batch_size,
        population="all rankable held-out positives in the preselected 79 diseases; successes and misses retained",
        unlabelled_reference="uniform from same-disease candidates excluding current held-out positives; not verified negatives",
        boundary="rank K+1 for a positive inside Top-K; rank K for a positive outside Top-K",
        boundary_tie_policy="non-tied primary boundary figures; tied pairs kept in a separate stratum and raw records",
        aggregation="reference draws within positive, positives within disease, equal diseases, then equal folds",
        output_space="signed within-model raw log-odds differences; not performance gain",
        background="frozen tree_path_dependent training-path background, shared by both sides of every contrast",
        attribute_definitions=ATTRIBUTE_DEFINITIONS, classifier_training=False, PCA_refitting=False,
        PCA_layout="restore original tall randomized-SVD row-view strides; frozen parameter hashes unchanged",
        performance_metrics_recomputed=False, implementation_sha256={s: sha256(Path(root) / s) for s in implementation})


def restore_pca(context, fold):
    import joblib
    from sklearn.decomposition import PCA
    from .ndcg_tree_inference import _CONTEXT
    from .rank256_experiments import array_sha256
    from .rank256_pca_layout import restore_fitted_components_layout
    info = context["folds"][str(fold)]
    if sha256(info["pca_file"]) != info["pca_file_sha256"]:
        raise ValueError("Original PCA changed after preflight")
    pca = joblib.load(info["pca_file"])
    if (not isinstance(pca, PCA) or pca.whiten or pca.components_.shape[0] != 16
            or array_sha256(pca.components_) != info["pca_identity"]["components_sha256"]
            or array_sha256(pca.mean_) != info["pca_identity"]["mean_sha256"]):
        raise ValueError("Cached PCA does not match the frozen classifier")
    layout = restore_fitted_components_layout(pca)
    if (array_sha256(pca.components_) != info["pca_identity"]["components_sha256"]
            or array_sha256(pca.mean_) != info["pca_identity"]["mean_sha256"]):
        raise ValueError("PCA parameter fingerprint changed during layout recovery")
    _CONTEXT["lookup"].pca, _CONTEXT["lookup"].n_components = pca, 16
    print(f"fold={fold} PCA_layout_restored={layout['restored_strides']} parameter_hashes_unchanged", flush=True)
    return layout


def verify_snapshot_row(old, current, *, folder, fold, disease, gene, pca_layout):
    """Keep exact equality; publish a useful diagnostic instead of relaxing it."""
    old, current = np.asarray(old), np.asarray(current)
    if old.shape != (30,) or current.shape != (30,):
        raise ValueError("Expected one original and one reconstructed 30-column row")
    if np.array_equal(old, current):
        return
    from .rank256_sirer import FEATURE_NAMES
    changed = np.flatnonzero(old != current)
    path = Path(folder) / "INPUT_MISMATCH.json"
    atomic_json(path, dict(fold=int(fold), disease=int(disease), gene=int(gene),
        differing_columns=changed.tolist(), feature_names=[FEATURE_NAMES[i] for i in changed],
        original_values=old[changed].astype(float).tolist(), current_values=current[changed].astype(float).tolist(),
        max_abs_error=float(np.max(np.abs(old - current))), PCA_layout=pca_layout,
        action="STOP; no tolerance relaxation, classifier training or SHAP calculation"))
    raise ValueError(f"fold={fold} disease={disease} gene={gene}: input differs in columns {changed.tolist()}; diagnostics={path}")


def build_inputs(root, args, context, fold, folder, identity):
    from .ndcg_supplement import queries_from_fold, positive_rank_block
    from .ndcg_tree_inference import _CONTEXT
    from .rank256_explainability_runtime import _features_for_genes, _load_rank_reference, _model_loader
    from .splits import pairs_to_matrix
    from .v5_features import build_final21_scorer
    data = _CONTEXT["data"]
    train, test, invalid = _CONTEXT["folds"][fold - 1]
    keys = lambda a: a[:, 0] * data.n_diseases + a[:, 1]
    if np.intersect1d(keys(train), np.r_[keys(test), keys(invalid)]).size:
        raise ValueError("Test/invalid edges leaked into the feature graph")
    info = context["folds"][str(fold)]
    query_map = {int(q[0]): q for q in queries_from_fold(train, test)}
    selected = [query_map[d] for d in info["selected_diseases"][:args.diseases_per_fold]]
    source_reference = context["frozen"]["references"][str(fold)]
    original_ranks = _load_rank_reference(source_reference["path"], selected, fold)
    pca_layout = restore_pca(context, fold)
    inspection = context["frozen"]["inspection"]
    print(f"fold={fold} building_train_only_graph cached_PCA_verified", flush=True)
    scorer = build_final21_scorer(pairs_to_matrix(train, data.association.shape), _CONTEXT["views"],
        matrix_rank=256, hypergraph_rank=128, seed=inspection["original_contract"]["seed"] + fold - 1)
    model_path = Path(inspection["archive"]) / f"fold_{fold:02d}/anchor.joblib"
    model = _model_loader(model_path, identity["model_sha256"])
    blocks, counts_blocks, rows, plans = [], [], [], []
    old_folder = Path(context["source_directory"]) / f"global/fold_{fold:02d}"
    original = load_arrays(old_folder, "inputs", info["input_identity"])[0]
    anchors = {(int(d), int(g)): original["features"][i]
               for i, (d, g, cohort, positive) in enumerate(original["rows"])}
    offset, overlaps = 0, 0
    for number, (disease, genes, relevant) in enumerate(selected):
        x, counts = _features_for_genes(_CONTEXT, scorer, genes, disease)
        scores = model.predict_proba(np.ascontiguousarray(x))[:, 1].astype(np.float32)
        if positive_rank_block(scores, genes, relevant) != original_ranks[int(disease)]:
            raise ValueError(f"fold={fold} disease={disease}: original held-out ranks differ")
        plan = make_query_plan(genes, relevant, scores, disease=disease, fold=fold, seed=args.seed,
                               k=args.k, reference_size=args.reference_size, repeats=args.reference_repeats)
        chosen = np.array(plan["needed_indices"], dtype=np.int64)
        for i in chosen:
            old = anchors.get((int(disease), int(genes[i])))
            if old is not None:
                verify_snapshot_row(old, x[i], folder=folder, fold=fold, disease=disease,
                                    gene=int(genes[i]), pca_layout=pca_layout)
                overlaps += 1
        blocks.append(x[chosen]); counts_blocks.append(counts[chosen])
        rows.extend((int(disease), int(genes[i]), int(int(genes[i]) in relevant), int(counts[i, 0] > 0)) for i in chosen)
        plans.append(remap_plan(plan, chosen, offset))
        offset += len(chosen)
        if number == 0 or (number + 1) % 10 == 0 or number + 1 == len(selected):
            print(f"fold={fold} queries_verified={number + 1}/{len(selected)} heldout_positives={sum(p['rankable_positive_count'] for p in plans)}", flush=True)
    arrays = dict(features=np.vstack(blocks).astype(np.float32), counts=np.vstack(counts_blocks), rows=np.array(rows, dtype=np.int64))
    details = dict(query_plans=plans, original_positive_ranks_match=True, matching_79_feature_rows=overlaps,
                   PCA_reused_without_fit=True, PCA_layout=pca_layout, test_edges_used_in_graph=False)
    save_arrays(folder, "inputs", arrays, identity, details)
    del scorer, model
    gc.collect()
    return arrays, details


def fold_result(folder, identity, arrays, details, values, repeats):
    fold = identity["fold"]
    records = contrast_records(details["query_plans"], values["phi"], values["raw"], values["probability"], fold)
    summary = {}
    for kind in ("uniform_unlabelled_reference", "top_k_boundary"):
        for stratum in ("all", "top_k", "below_k"):
            summary[f"{kind}/{stratum}"] = summarize_records(records, kind, stratum,
                tie_policy="non_tied" if kind == "top_k_boundary" else "all")
    for stratum in ("all", "top_k", "below_k"):
        summary[f"top_k_boundary_tied/{stratum}"] = summarize_records(records, "top_k_boundary", stratum, tie_policy="tied")
    for repeat in range(repeats):
        summary[f"reference_draw_{repeat}"] = summarize_records(records, "uniform_unlabelled_reference", repeat=repeat)
    result = dict(identity=identity, status="complete", summary=summary,
        selected_diseases=len(details["query_plans"]),
        heldout_positives=sum(q["relevant_count"] for q in details["query_plans"]),
        rankable_positives=sum(q["rankable_positive_count"] for q in details["query_plans"]),
        unrankable_genes=sum(len(q["unrankable_genes"]) for q in details["query_plans"]),
        no_unlabelled_reference_diseases=sum(q["unlabelled_pool_size"] == 0 for q in details["query_plans"]),
        boundary_probability_tie_pairs=sum(r["kind"] == "top_k_boundary" and r["archived_probability_tie"] for r in records),
        max_additivity_error=float(values["max_additivity_error"][0]),
        attributions_sha256=sha256(Path(folder) / "attributions.npz"))
    atomic_json(Path(folder) / "result.json", result)
    exported = [{**{k: v for k, v in r.items() if k != "group_delta"},
                 **{k: v for k, v in zip(GROUPS, r["group_delta"])}} for r in records]
    if exported:
        write_csv(Path(folder) / "positive_score_contrasts.csv", exported, list(exported[0]))
    return result


def run_folds(root, args, context, contract_sha):
    from .ndcg_tree_inference import init_worker
    from .rank256_explainability_runtime import _model_loader
    reports, initialized = [], False
    for fold in range(1, args.folds + 1):
        folder = Path(args.output_dir) / f"fold_{fold:02d}"
        model_sha = context["frozen"]["inspection"]["model_sha256"][f"{fold}/anchor"]
        identity = dict(contract_sha256=contract_sha, fold=fold, model_sha256=model_sha)
        cached = load_arrays(folder, "inputs", identity)
        if cached is None:
            if not initialized:
                init_worker(root, context["frozen"]["inspection"]["input_paths"], args.threads)
                initialized = True
            arrays, details = build_inputs(root, args, context, fold, folder, identity)
        else:
            arrays, metadata = cached
            details = metadata["details"]
        shap_identity = dict(identity, feature_snapshot_sha256=sha256(folder / "inputs.npz"))
        cached = load_arrays(folder, "attributions", shap_identity)
        if cached is None:
            model_path = Path(context["frozen"]["inspection"]["archive"]) / f"fold_{fold:02d}/anchor.joblib"
            values = explain_snapshot(folder / "chunks", shap_identity, arrays["features"],
                                      lambda: _model_loader(model_path, model_sha), args.batch_size)
            save_arrays(folder, "attributions", values, shap_identity)
        else:
            values = cached[0]
        validate_additivity(values["phi"], values["base"][0], values["raw"], values["probability"])
        reports.append(fold_result(folder, identity, arrays, details, values, args.reference_repeats))
        atomic_json(Path(args.output_dir) / "progress.json", dict(contract_sha256=contract_sha,
                    folds_completed=len(reports), requested_folds=args.folds))
        print(f"rank_explanation_completed_folds={len(reports)}/{args.folds}", flush=True)
    return reports
