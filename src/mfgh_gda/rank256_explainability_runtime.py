"""Read-only artifact recovery for final rank256 explanations (no tree fitting)."""
from __future__ import annotations

import gc
import json
import platform
from importlib import metadata
from pathlib import Path

import numpy as np

from .rank256_explainability import (
    CASES, GROUPS, MODEL_VERSION, VERSION, atomic_json, attribution_contrast,
    digest, disease_macro, explain_snapshot, group_values, load_arrays,
    read_json, sample_candidate_rows, save_arrays, select_queries, sha256,
    validate_output, write_csv,
)


def runtime_versions():
    result = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "shap", "numba", "matplotlib", "pandas"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def check_runtime(expected, actual):
    mismatches = {k: {"archived": expected.get(k), "current": actual.get(k)}
                  for k in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
                  if expected.get(k) != actual.get(k)}
    if expected.get("python", "").split(".")[:2] != actual["python"].split(".")[:2]:
        mismatches["python"] = {"archived": expected.get("python"), "current": actual["python"]}
    if mismatches:
        raise ValueError("Use the archived numerical environment; differences=" + json.dumps(mismatches))


def _check_fingerprints(root, fingerprints):
    for relative, expected in fingerprints["source_files_sha256"].items():
        path = root / relative
        import hashlib
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Frozen feature source changed: {path}")
    files = {}
    for name, expected in fingerprints["input_files_sha256"].items():
        if name == "lore_lookup":
            path = root / "data/processed/lore/pair_embedding_lookup.npz"
        elif name == "statement_cache":
            path = root / "data/processed/lore/sirer_statement_cache.npz"
        elif name == "official_folds":
            path = root / "data/raw/hergepred/dis_gene_cv10.json"
        elif name.startswith("biological_views/"):
            path = root / "data/processed/hergepred" / name
        else:
            path = root / "data/processed" / name
        if sha256(path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
        files[name] = str(path)
    return files


def verify_case_slices(meta, ranks, scores, materials, comparison_rank):
    """Read only the three original array slices; no classifier execution."""
    import hashlib
    shape = (len(meta["model_names"]), len(meta["diseases"]), len(meta["genes"]))
    if ranks.shape != shape or scores.shape != shape:
        raise ValueError("Frozen case array dimensions differ from the entity mapping")
    mi = meta["model_names"].index("hgb_lore_sirer_rank256")
    for case, cui, _ in CASES:
        disease = meta["diseases"].index(cui)
        r, s = np.asarray(ranks[mi, disease]), np.asarray(scores[mi, disease])
        expected = materials["cases"][case]
        if (hashlib.sha256(r.tobytes()).hexdigest() != expected["case_rank_slice_sha256"]
                or hashlib.sha256(s.tobytes()).hexdigest() != expected["case_score_slice_sha256"]):
            raise ValueError("Original case ranking/scores changed after material extraction")
        candidates = np.flatnonzero(r > 0)
        order = candidates[np.lexsort((candidates, -s[candidates]))]
        if (not np.isfinite(s[candidates]).all()
                or not np.array_equal(r[order], np.arange(1, len(order) + 1))
                or [meta["genes"][g] for g in order[:20]] != expected["genes_in_rank_order"]
                or comparison_rank > len(order)):
            raise ValueError("Case rank ordering, candidate names or comparison rank differs")


def preflight(root, args):
    """Hash checks only: no model deserialization, PCA fit, SHAP or prediction."""
    from .ndcg_tree_inference import inspect_archive
    from .sirer_parameter_sensitivity import contract_digest
    root = Path(root).resolve()
    archive, reference, cases = (Path(p).resolve() for p in (args.archive_dir, args.reference_dir, args.case_archive))
    validate_output(root, args.output_dir, [archive, reference, cases, args.case_materials])
    current = runtime_versions()
    context = dict(root=str(root), runtime=current)
    if args.mode in ("all", "global"):
        print("checking_frozen_tenfold_models_and_inputs", flush=True)
        inspected = inspect_archive(root, archive, ["anchor"])
        contract = inspected["original_contract"]
        if contract["matrix_rank"] != 256 or contract["hypergraph_rank"] != 128 or contract["threads"] != args.threads:
            raise ValueError("Keep the archived rank256/rank128 structure and thread count (4 for this archive)")
        check_runtime(contract["fingerprints"]["runtime_versions"], current)
        ref_manifest = read_json(reference / "manifest.json")
        ref_contract = ref_manifest["contract"]
        if (contract_digest(ref_contract) != ref_manifest["contract_sha256"]
                or ref_contract.get("smoke") or ref_contract.get("study") != "semantic"
                or ref_contract.get("seed") != contract["seed"]
                or ref_contract.get("matrix_rank") != 256 or ref_contract.get("hypergraph_rank") != 128):
            raise ValueError("Require the original complete rank256 semantic study as the saved-rank reference")
        references = {}
        for fold in range(1, 11):
            folder = reference / f"fold_{fold:02d}/retain_100"
            report, state = read_json(folder / "result.json"), read_json(folder / "training_state.json")
            main = read_json(archive / f"fold_{fold:02d}/result.json")
            if (report.get("status") != "complete" or report.get("fold") != fold
                    or report.get("contract_sha256") != ref_manifest["contract_sha256"]
                    or state.get("contract_sha256") != ref_manifest["contract_sha256"]
                    or state["models"]["full"]["sha256"] != inspected["model_sha256"][f"{fold}/anchor"]
                    or report["queries"] != main["evaluated_diseases"]
                    or report["candidate_pairs"] != main["candidate_pairs"]
                    or state["split_hashes"]["PCA_components"] != main["pca_components_sha256"]
                    or state["split_hashes"]["PCA_mean"] != main["pca_mean_sha256"]):
                raise ValueError(f"Reference model or PCA differs in fold {fold}")
            rank_path = folder / "disease_ranks.jsonl"
            if sha256(rank_path) != report["disease_ranks_sha256"]:
                raise ValueError(f"Archived positive ranks changed: {rank_path}")
            references[str(fold)] = dict(path=str(rank_path), sha256=report["disease_ranks_sha256"],
                                         training_state_sha256=sha256(folder / "training_state.json"))
        context.update(inspection=inspected, references=references)
    if args.mode in ("all", "cases"):
        print("checking_final_case_model_and_ranking_sources", flush=True)
        meta = read_json(cases / "metadata.json")
        settings = meta["settings"]
        if (meta.get("status") != "complete" or meta.get("experiment_kind") != "final_full_retrain"
                or settings.get("model_version") != MODEL_VERSION or settings.get("smoke")
                or settings["matrix_rank"] != 256 or settings["hypergraph_rank"] != 128
                or settings["threads"] != args.threads):
            raise ValueError("Require the completed original final rank256 case archive, with its original threads")
        check_runtime(settings["input_fingerprints"]["runtime_versions"], current)
        inputs = _check_fingerprints(root, settings["input_fingerprints"])
        materials = Path(args.case_materials).resolve()
        material_manifest = materials / "case_input_manifest.json"
        case_inputs = read_json(material_manifest)
        if (case_inputs["model_version"] != MODEL_VERSION
                or case_inputs["ranking_metadata_sha256"] != sha256(cases / "metadata.json")):
            raise ValueError("Case materials refer to another model/ranking archive")
        ranks = np.load(cases / "ranks.npy", mmap_mode="r", allow_pickle=False)
        scores = np.load(cases / "scores.npy", mmap_mode="r", allow_pickle=False)
        verify_case_slices(meta, ranks, scores, case_inputs, args.comparison_rank)
        del ranks, scores
        artifacts = {name: sha256(cases / name) for name in
                     ("metadata.json", "fitted_rankers.joblib", "lore_pca.joblib", "scores.npy", "ranks.npy", "completed.npy")}
        optional = {}
        for key, path in (("case_evidence", materials / "evidence_review.tsv"),
                          ("lore_source_audit", root / "output/analysis/20261029_rank256_case_literature/lore_source_audit.json")):
            if path.is_file():
                optional[key] = dict(path=str(path), sha256=sha256(path))
        context["cases"] = dict(directory=str(cases), input_paths=inputs, metadata=meta,
                                artifact_sha256=artifacts, material_manifest_sha256=sha256(material_manifest),
                                material_manifest=case_inputs, evidence_sources=optional)
    return context


def make_contract(root, args, context):
    code = ["run_py/79_explain_rank256_model.py", "src/mfgh_gda/rank256_explainability.py",
            "src/mfgh_gda/rank256_explainability_runtime.py", "src/mfgh_gda/rank256_explainability_plots.py"]
    return dict(version=VERSION, model_version=MODEL_VERSION, mode=args.mode, smoke=args.smoke,
                diseases_per_fold=args.diseases_per_fold, candidates_per_disease=args.candidates_per_disease,
                statement_candidates_per_disease=args.statement_candidates_per_disease,
                case_top_k=args.case_top_k, comparison_rank=args.comparison_rank,
                seed=args.seed, threads=args.threads, batch_size=args.batch_size,
                perturbation="tree_path_dependent", output_space="binary_raw_log_odds",
                group_definition={k: list(v) for k, v in GROUPS.items()},
                grouping_policy="sum signed column SHAP values; global = mean(abs(group sum)), not sum(abs(columns))",
                global_population="uniform candidate sampling, equal diseases within fold then equal folds",
                statement_diagnostic="separate conditional sample of statement-covered candidates; never pooled globally",
                source=context, implementation_sha256={p: sha256(Path(root) / p) for p in code},
                classifier_training=False, performance_metrics_recomputed=False)


def _load_rank_reference(path, selected, fold):
    wanted, result = {int(d) for d, _, _ in selected}, {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["setting"] == "full" and int(row["disease"]) in wanted:
                disease = int(row["disease"])
                if row["fold"] != fold or row["condition"] != "retain_100" or disease in result:
                    raise ValueError("Duplicate or incompatible original rank reference")
                result[disease] = {k: row[k] for k in ("candidate_count", "positive_ranks")}
    if set(result) != wanted:
        raise ValueError("Original positive-rank reference is incomplete")
    return result


def _features_for_genes(context, scorer, genes, disease):
    from .rank256_sirer import sirer_input
    diseases = np.full(len(genes), disease, dtype=np.int64)
    counts = context["statements"].lookup(genes, diseases)
    raw = scorer.pair_features(np.column_stack((genes, diseases)))
    _, features = sirer_input(raw, context["lookup"].transform(genes, diseases), counts)
    scorer.clear_path_cache()
    return features, counts


def build_global_features(root, args, context, fold, folder, identity):
    from .ndcg_supplement import positive_rank_block, queries_from_fold
    from .ndcg_tree_inference import _CONTEXT, verified_fold_pca
    from .splits import pairs_to_matrix
    from .v5_features import build_final21_scorer
    import joblib
    inspection = context["inspection"]
    train, test, invalid = _CONTEXT["folds"][fold - 1]
    # Graph features use this fold's training associations only.
    keys = lambda a: a[:, 0] * _CONTEXT["data"].n_diseases + a[:, 1]
    if np.intersect1d(keys(train), np.r_[keys(test), keys(invalid)]).size:
        raise ValueError("Official test/invalid association leaked into the feature graph")
    selected = select_queries(queries_from_fold(train, test), args.diseases_per_fold, args.seed, fold)
    reference = _load_rank_reference(context["references"][str(fold)]["path"], selected, fold)
    pca = verified_fold_pca(fold, inspection, folder)
    contract = inspection["original_contract"]
    print(f"fold={fold} rebuilding_frozen_evaluation_features diseases={len(selected)}", flush=True)
    scorer = build_final21_scorer(pairs_to_matrix(train, _CONTEXT["data"].association.shape), _CONTEXT["views"],
                                 matrix_rank=256, hypergraph_rank=128, seed=contract["seed"] + fold - 1)
    model = joblib.load(Path(inspection["archive"]) / f"fold_{fold:02d}/anchor.joblib")
    blocks, rows, all_counts = [], [], []
    for index, (disease, genes, relevant) in enumerate(selected):
        x, counts = _features_for_genes(_CONTEXT, scorer, genes, disease)
        frozen_scores = model.predict_proba(np.ascontiguousarray(x))[:, 1].astype(np.float32)
        if positive_rank_block(frozen_scores, genes, relevant) != reference[int(disease)]:
            raise ValueError(f"fold={fold} disease={disease}: reconstructed positive ranks differ; no attribution published")
        uniform, covered = sample_candidate_rows(genes, counts, args.candidates_per_disease,
                                                args.statement_candidates_per_disease, args.seed, fold, disease)
        for cohort, chosen in ((0, uniform), (1, covered)):
            if not len(chosen):
                continue
            blocks.append(x[chosen]); all_counts.append(counts[chosen])
            # Rows: disease, gene, population (0 uniform / 1 covered), held-out positive.
            rows.extend((int(disease), int(genes[i]), cohort, int(int(genes[i]) in relevant)) for i in chosen)
        if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(selected):
            print(f"fold={fold} features_and_saved_ranks_verified={index + 1}/{len(selected)}", flush=True)
    arrays = dict(features=np.vstack(blocks).astype(np.float32), counts=np.vstack(all_counts),
                  rows=np.asarray(rows, dtype=np.int64))
    details = dict(pca=pca, selected_diseases=[int(d) for d, _, _ in selected],
                   sampled_candidate_rows=int(np.sum(arrays["rows"][:, 2] == 0)),
                   statement_diagnostic_rows=int(np.sum(arrays["rows"][:, 2] == 1)),
                   all_selected_query_positive_ranks_match=True,
                   test_edges_used_in_graph=False, matrix_rank=256, hypergraph_rank=128)
    save_arrays(folder, "inputs", arrays, identity, details)
    del scorer, model
    gc.collect()
    return arrays


def _model_loader(path, expected_sha):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    if sha256(path) != expected_sha:
        raise ValueError("Frozen classifier changed after preflight")
    model = joblib.load(path)
    if not isinstance(model, HistGradientBoostingClassifier) or model.n_features_in_ != 30 or len(model.classes_) != 2:
        raise ValueError("Require the frozen 30-column binary HGB classifier")
    return model


def _cohort_summary(phi, rows, cohort):
    chosen = rows[:, 2] == cohort
    if not np.any(chosen):
        return None
    g, d = group_values(phi[chosen]), rows[chosen, 0]
    return dict(rows=int(chosen.sum()), diseases=int(len(np.unique(d))),
                group_mean_abs=disease_macro(np.abs(g), d).tolist(),
                group_mean_signed=disease_macro(g, d).tolist(),
                attribute_mean_abs=disease_macro(np.abs(phi[chosen, 23:30]), d).tolist())


def run_global(root, args, context, contract_sha):
    from .ndcg_tree_inference import init_worker
    output = Path(args.output_dir)
    reports, initialized = [], False
    for fold in range(1, args.folds + 1):
        folder = output / f"global/fold_{fold:02d}"
        identity = dict(contract_sha256=contract_sha, scope="held_out_disease_candidates", fold=fold,
                        model_sha256=context["inspection"]["model_sha256"][f"{fold}/anchor"])
        cached = load_arrays(folder, "inputs", identity)
        if cached is None:
            if not initialized:
                init_worker(root, context["inspection"]["input_paths"], args.threads, output / "pca_cache")
                initialized = True
            arrays = build_global_features(root, args, context, fold, folder, identity)
        else:
            arrays = cached[0]
            print(f"fold={fold} reusing_verified_feature_snapshot", flush=True)
        shap_identity = dict(identity, feature_snapshot_sha256=sha256(folder / "inputs.npz"))
        shap_cached = load_arrays(folder, "attributions", shap_identity)
        if shap_cached is None:
            path = Path(context["inspection"]["archive"]) / f"fold_{fold:02d}/anchor.joblib"
            values = explain_snapshot(folder / "chunks", shap_identity, arrays["features"],
                                      lambda: _model_loader(path, identity["model_sha256"]), args.batch_size)
            save_arrays(folder, "attributions", values, shap_identity)
        else:
            values = shap_cached[0]
        report = dict(identity=identity, status="complete", base_value=float(values["base"][0]),
                      max_additivity_error=float(values["max_additivity_error"][0]),
                      uniform=_cohort_summary(values["phi"], arrays["rows"], 0),
                      statement_covered=_cohort_summary(values["phi"], arrays["rows"], 1),
                      attribution_snapshot_sha256=sha256(folder / "attributions.npz"))
        atomic_json(folder / "result.json", report)
        reports.append(report)
        atomic_json(output / "global/summary.json", dict(status="complete" if len(reports) == args.folds else "partial",
                    folds_requested=args.folds, folds_completed=len(reports), official_tenfold_complete=len(reports) == 10,
                    contract_sha256=contract_sha, fold_reports=reports))
        print(f"explainability_completed_folds={len(reports)}/{args.folds}", flush=True)
    return reports


def _case_evidence(context):
    import csv
    sources = context["cases"]["evidence_sources"]
    rows = {}
    if "case_evidence" in sources:
        with Path(sources["case_evidence"]["path"]).open(encoding="utf-8-sig", newline="") as stream:
            rows = {(r["case_name"], r["gene_symbol"]): r for r in csv.DictReader(stream, delimiter="\t")}
    lore = {}
    if "lore_source_audit" in sources:
        lore = {(r["case_name"], r["gene_symbol"]): r
                for r in read_json(sources["lore_source_audit"]["path"])["cases"]}
    return rows, lore


def case_evidence_fields(case, gene, counts, evidence, lore, lookup, data, disease):
    reviewed = evidence.get((case, gene), {})
    entry = lore.get((case, gene), {})
    alias = (case == "liver_cancer" and gene == "FPEVF") or reviewed.get("alias_matches_benchmark_known") in ("1", "True", "true")
    verified = False
    if entry and len(entry.get("mesh_ids", [])) == 1:
        options = entry["mesh_mapping_cuis"].get(entry["mesh_ids"][0], [])
        gene_index = data.genes.index(gene)
        option_indices = [data.diseases.index(cui) for cui in options if cui in data.diseases]
        keys = set(map(int, lookup.keys))
        hits = [d for d in option_indices if gene_index * data.n_diseases + d in keys]
        verified = (hits == [disease] and entry.get("relation_rows") == int(counts[0])
                    and len(entry.get("pmids", [])) == int(counts[1]) and counts[0] > 0)
    return dict(normalized_gene_symbol=reviewed.get("normalized_gene_symbol") or ("DEPDC5" if gene == "FPEVF" else gene),
                known_alias=alias, novelty_eligible=not alias,
                reviewed_support_pmid=reviewed.get("pmid_or_doi", ""),
                reviewed_support_summary=reviewed.get("evidence_summary", ""),
                source_alignment_and_counts_match=bool(verified),
                released_lore_pmids=entry.get("pmids", []),
                released_lore_examples=entry.get("examples", []),
                source_excerpt_scope=("pair alignment and aggregate counts verified; sampled original source excerpts"
                                      if verified else "same MeSH/gene reference material; not established as this model input"))


def build_case_features(root, args, context, identity):
    import joblib
    from .data import load_processed
    from .features import load_biological_views
    from .lore_features import LoreProjector
    import hashlib
    from .sirer_evidence_audit import load_statement_cache
    from .v5_features import build_final21_scorer
    info = context["cases"]
    directory, meta = Path(info["directory"]), info["metadata"]
    data = load_processed(Path(root) / "data/processed/hergepred")
    if list(data.genes) != meta["genes"] or list(data.diseases) != meta["diseases"]:
        raise ValueError("Case gene/disease mapping differs")
    inputs = info["input_paths"]
    lookup = LoreProjector.load(Path(inputs["lore_lookup"]), n_diseases=data.n_diseases)
    payload = joblib.load(directory / "lore_pca.joblib")
    lookup.pca, lookup.n_components = payload["pca"], payload["n_components"]
    views = load_biological_views(Path(root) / "data/processed/hergepred/biological_views")
    statements = load_statement_cache(Path(inputs["statement_cache"]))
    scorer = build_final21_scorer(data.association, views, matrix_rank=256, hypergraph_rank=128,
                                 seed=meta["settings"]["seed"])
    fitted = joblib.load(directory / "fitted_rankers.joblib")
    model_name = "hgb_lore_sirer_rank256"
    model, mi = fitted.models[model_name], meta["model_names"].index(model_name)
    scores, ranks = (np.load(directory / f"{n}.npy", mmap_mode="r", allow_pickle=False) for n in ("scores", "ranks"))
    completed = np.load(directory / "completed.npy", mmap_mode="r", allow_pickle=False)
    if not np.all(completed) or model.n_features_in_ != 30:
        raise ValueError("Incomplete case archive or wrong model input")
    evidence, lore = _case_evidence(context)
    rows, blocks, count_blocks, case_info = [], [], [], []
    for case_index, (case, cui, label) in enumerate(CASES):
        disease = data.diseases.index(cui)
        genes = np.arange(data.n_genes, dtype=np.int64)
        x, counts = _features_for_genes(dict(lookup=lookup, statements=statements), scorer, genes, disease)
        current = model.predict_proba(np.ascontiguousarray(x))[:, 1].astype(np.float32)
        row_ranks = np.asarray(ranks[mi, disease])
        row_scores = np.asarray(scores[mi, disease])
        eligible = np.flatnonzero(row_ranks > 0)
        known = data.association.tocsc()[:, disease].indices
        if np.intersect1d(eligible, known).size or not np.isfinite(row_scores[eligible]).all():
            raise ValueError("Case candidate list includes benchmark-known associations")
        expected = info["material_manifest"]["cases"][case]
        if (hashlib.sha256(row_ranks.tobytes()).hexdigest() != expected["case_rank_slice_sha256"]
                or hashlib.sha256(row_scores.tobytes()).hexdigest() != expected["case_score_slice_sha256"]):
            raise ValueError("Original case ranking/scores changed after material extraction")
        order = eligible[np.lexsort((eligible, -current[eligible]))]
        original_top = eligible[np.argsort(row_ranks[eligible], kind="stable")][:20]
        if not np.array_equal(order[:20], original_top):
            raise ValueError(f"Case {case}: reconstructed Top-20 differs from the frozen candidate list")
        error = float(np.max(np.abs(current[eligible] - row_scores[eligible])))
        if error > 2e-7:
            raise ValueError(f"Case {case}: original probabilities differ; max_error={error}")
        top = original_top[:args.case_top_k]
        comparison = eligible[row_ranks[eligible] == args.comparison_rank]
        if len(comparison) != 1:
            raise ValueError("Requested comparison rank is absent from the original case list")
        chosen = np.r_[top, comparison]
        blocks.append(x[chosen]); count_blocks.append(counts[chosen])
        for position, gene_id in enumerate(chosen):
            gene = data.genes[int(gene_id)]
            fields = case_evidence_fields(case, gene, counts[gene_id], evidence, lore, lookup, data, disease)
            rows.append((case_index, disease, int(gene_id), int(row_ranks[gene_id]), int(position == len(top))))
            case_info.append(dict(case=case, case_label=label, disease_id=cui, gene_symbol=gene,
                                  archived_probability=float(row_scores[gene_id]), **fields))
        print(f"case={case} original_top20_and_scores_verified max_error={error:.3g}", flush=True)
    arrays = dict(features=np.vstack(blocks).astype(np.float32), counts=np.vstack(count_blocks),
                  rows=np.asarray(rows, dtype=np.int64))
    save_arrays(Path(args.output_dir) / "cases", "inputs", arrays, identity,
                dict(rows=case_info, all_case_top20_match=True, case_population="frozen full-data case candidates"))
    del scorer, views, fitted, model
    gc.collect()
    return arrays


def run_cases(root, args, context, contract_sha):
    import joblib
    output = Path(args.output_dir) / "cases"
    identity = dict(contract_sha256=contract_sha, scope="full_data_case_model",
                    model_sha256=context["cases"]["artifact_sha256"]["fitted_rankers.joblib"])
    cached = load_arrays(output, "inputs", identity)
    arrays = build_case_features(root, args, context, identity) if cached is None else cached[0]
    shap_identity = dict(identity, feature_snapshot_sha256=sha256(output / "inputs.npz"))
    cached = load_arrays(output, "attributions", shap_identity)
    if cached is None:
        def load_model():
            fitted = joblib.load(Path(context["cases"]["directory"]) / "fitted_rankers.joblib")
            return fitted.models["hgb_lore_sirer_rank256"]
        values = explain_snapshot(output / "chunks", shap_identity, arrays["features"], load_model, args.batch_size)
        save_arrays(output, "attributions", values, shap_identity)
    else:
        values = cached[0]
    details = read_json(output / "inputs.json")["details"]["rows"]
    if not np.allclose(values["probability"], [d["archived_probability"] for d in details], rtol=0, atol=2e-7):
        raise ValueError("Case SHAP snapshots refer to a different classifier/output")
    grouped = group_values(values["phi"])
    export_rows = []
    for i, d in enumerate(details):
        export_rows.append(dict(**d, rank=int(arrays["rows"][i, 3]), comparison=bool(arrays["rows"][i, 4]),
                    base_value=float(values["base"][0]), raw_score=float(values["raw"][i]),
                    probability=float(values["probability"][i]),
                    **{k: float(v) for k, v in zip(GROUPS, grouped[i])},
                    statement_count=int(arrays["counts"][i, 0]), pmid_count=int(arrays["counts"][i, 1])))
    pairs = []
    for case_id, (case, _, _) in enumerate(CASES):
        indices = np.flatnonzero(arrays["rows"][:, 0] == case_id)
        first, other = int(indices[0]), int(indices[-1])
        delta = attribution_contrast(values["phi"][first], values["phi"][other],
                                     values["raw"][first], values["raw"][other])
        pairs.append(dict(case=case, first_gene=details[first]["gene_symbol"],
                          comparison_gene=details[other]["gene_symbol"], comparison_rank=args.comparison_rank,
                          raw_score_difference=float(values["raw"][first] - values["raw"][other]),
                          **{k: float(v) for k, v in zip(GROUPS, delta)}))
    atomic_json(output / "result.json", dict(status="complete", identity=identity, rows=export_rows,
                pairwise_contrasts=pairs, max_additivity_error=float(values["max_additivity_error"][0])))
    write_csv(output / "candidate_attributions.csv", export_rows, list(export_rows[0]))
    write_csv(output / "pairwise_contrasts.csv", pairs, list(pairs[0]))
    return export_rows
