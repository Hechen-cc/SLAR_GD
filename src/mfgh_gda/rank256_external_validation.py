"""External ClinVar labels evaluated on the frozen rank256 full-data rankings.

The primary candidate pool excludes every pair used as a supervised calibration
example, including sampled unlabelled pairs. A second, prespecified pool also
excludes pairs having a direct LORE vector or an aligned statement. Neither
protocol establishes a publication-date cutoff for the literature corpus.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
from types import SimpleNamespace
import urllib.request

import numpy as np
from scipy import sparse

from .evidence_study_design import ranks_metrics
from .ndcg_postprocess import ndcg_from_positive_ranks, read_json, sha256
from .sirer_parameter_sensitivity import atomic_json, exclusive_run_lock


ROOT = Path(__file__).resolve().parents[2]
VERSION = "rank256-external-clinvar-v1"
MODEL_VERSION = "sirer-rank256-30-v1"
MODELS = ("hgb_structure_rank256", "hgb_lore_concat_rank256", "hgb_lore_sirer_rank256")
LABELS = dict(zip(MODELS, ("关联结构", "结构＋文献语义", "完整模型")))
COHORTS = ("unseen_pairs", "unseen_pairs_no_direct_literature")
METRICS = ("AP", "NDCG@10", "MRR", "P@1", "R@10", "HR@10")
CLINVAR_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
REVIEW_STARS = {
    "criteria provided, multiple submitters, no conflicts": 2,
    "reviewed by expert panel": 3,
    "practice guideline": 4,
}
PATHOGENIC = frozenset(("pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"))
REQUIRED_COLUMNS = frozenset((
    "GeneID", "GeneSymbol", "ClinicalSignificance", "ReviewStatus", "PhenotypeIDS",
    "VariationID", "Assembly",
))
PAIR_FIELDS = ("disease_id", "gene_symbol", "gene_id", "variation_ids", "max_review_stars")


def write_tsv(path, rows, fields):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temporary, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_pairs(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def single_identity(row):
    """Reject ambiguity before intersection with the benchmark entity universe."""
    gene_ids = {value.strip() for value in re.split(r"[;,]", row["GeneID"]) if value.strip()}
    symbols = {value.strip() for value in re.split(r"[;,]", row["GeneSymbol"]) if value.strip()}
    cuis = set(re.findall(r"(?:MedGen|UMLS):(C\d+)\b", row["PhenotypeIDS"]))
    if len(gene_ids) != 1 or len(symbols) != 1 or len(cuis) != 1:
        return None
    gene_id, symbol, cui = next(iter(gene_ids)), next(iter(symbols)), next(iter(cuis))
    if not gene_id.isdecimal() or int(gene_id) < 1 or not row["VariationID"].strip().isdigit():
        return None
    return cui, symbol, gene_id


def parse_clinvar(path, genes, diseases):
    """Collapse unambiguous GRCh38, germline P/LP, >=2-star variants to pairs."""
    csv.field_size_limit(16 * 1024 * 1024)
    opener = gzip.open if Path(path).suffix == ".gz" else open
    counts = Counter()
    records = {}
    gene_ids_by_symbol = defaultdict(set)
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or ()):
            raise ValueError("ClinVar variant_summary lacks required columns")
        for row in reader:
            counts["input_rows"] += 1
            if row["Assembly"].strip() not in {"GRCh38", "GRCh38.p14"}:
                counts["other_assembly"] += 1
                continue
            significance = row["ClinicalSignificance"].strip().lower()
            stars = REVIEW_STARS.get(row["ReviewStatus"].strip().lower(), 0)
            if significance not in PATHOGENIC or stars < 2:
                counts["classification_or_review_filtered"] += 1
                continue
            identity = single_identity(row)
            if identity is None:
                counts["ambiguous_identity"] += 1
                continue
            cui, symbol, gene_id = identity
            if symbol not in genes or cui not in diseases:
                counts["outside_exact_benchmark_mapping"] += 1
                continue
            key = (cui, symbol)
            record = records.setdefault(key, {"gene_id": gene_id, "variants": set(), "stars": 0})
            gene_ids_by_symbol[symbol].add(gene_id)
            record["variants"].add(row["VariationID"].strip())
            record["stars"] = max(record["stars"], stars)
            counts["accepted_variant_rows"] += 1
    ambiguous_symbols = {symbol for symbol, ids in gene_ids_by_symbol.items() if len(ids) != 1}
    rows = []
    for (cui, symbol), record in sorted(records.items()):
        if symbol in ambiguous_symbols:
            counts["ambiguous_gene_id_pairs"] += 1
            continue
        rows.append({"disease_id": cui, "gene_symbol": symbol, "gene_id": record["gene_id"],
                     "variation_ids": ";".join(sorted(record["variants"], key=int)),
                     "max_review_stars": record["stars"]})
    counts["mapped_pairs"] = len(rows)
    counts["mapped_diseases"] = len({row["disease_id"] for row in rows})
    return rows, dict(counts)


def download_clinvar(destination):
    """Download to a temporary file and record the exact response and digest."""
    destination = Path(destination)
    receipt = destination.with_name(destination.name + ".download.json")
    if destination.exists():
        if receipt.exists() and read_json(receipt)["sha256"] != sha256(destination):
            raise ValueError("Cached ClinVar download differs from its receipt")
        print(f"reuse_clinvar={destination}", flush=True)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(CLINVAR_URL, headers={"User-Agent": "HGB-LORE-GDA-external-validation/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
        headers = dict(response.headers)
        total = int(response.headers.get("Content-Length", "0"))
        downloaded = 0
        next_log = 32 * 1024 * 1024
        while block := response.read(1024 * 1024):
            stream.write(block)
            downloaded += len(block)
            if downloaded >= next_log:
                print(f"clinvar_download_bytes={downloaded} expected_bytes={total or 'unknown'}", flush=True)
                next_log += 32 * 1024 * 1024
    if not downloaded or (total and downloaded != total):
        raise ValueError("ClinVar download is incomplete; rerun preparation")
    # Reading the actual tabular header catches HTML/error responses before publication.
    with gzip.open(temporary, "rt", encoding="utf-8-sig") as stream:
        if not REQUIRED_COLUMNS.issubset(stream.readline().strip().split("\t")):
            raise ValueError("Downloaded file is not the ClinVar variant summary")
    temporary.replace(destination)
    atomic_json(receipt, {"url": CLINVAR_URL, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                          "response_headers": headers, "bytes": downloaded, "sha256": sha256(destination),
                          "date_meaning": "retrieval/HTTP modification time; not association discovery time"})
    return destination


def inspect_archive(ranking_dir, processed_dir):
    ranking_dir, processed_dir = Path(ranking_dir), Path(processed_dir)
    meta = read_json(ranking_dir / "metadata.json")
    benchmark = read_json(processed_dir / "metadata.json")
    settings = meta.get("settings", {})
    if (meta.get("format_version") != "rank256-sirer-ranking-v1" or meta.get("status") != "complete"
            or meta.get("experiment_kind") != "final_full_retrain"
            or settings.get("smoke") is not False or settings.get("model_version") != MODEL_VERSION
            or tuple(meta["model_names"]) != MODELS):
        raise ValueError("External validation requires completed formal rank256 full-data rankings")
    if meta["genes"] != benchmark["genes"] or meta["diseases"] != benchmark["diseases"]:
        raise ValueError("Benchmark and ranking entity order differs")
    if settings["data_source_sha256"] != benchmark["source_sha256"]:
        raise ValueError("Benchmark source differs from the exported model")
    completed = np.load(ranking_dir / "completed.npy", mmap_mode="r", allow_pickle=False)
    if completed.shape != (len(meta["diseases"]),) or not completed.all():
        raise ValueError("Ranking archive has unfinished diseases")
    ranks = np.load(ranking_dir / "ranks.npy", mmap_mode="r", allow_pickle=False)
    expected = (3, len(meta["diseases"]), len(meta["genes"]))
    if ranks.shape != expected or ranks.dtype.kind not in "ui":
        raise ValueError("Invalid frozen-rank array")
    association = sparse.load_npz(processed_dir / "association.npz").tocsr()
    if association.shape != (len(meta["genes"]), len(meta["diseases"])) or association.nnz != meta["known_associations"]:
        raise ValueError("Association matrix does not match the ranking archive")
    return meta, association, ranks


def calibration_negative_ids(meta, association, folds, root=ROOT):
    """Replay only the original sampler, without constructing any model features."""
    from .splits import pair_linear_ids, sample_same_disease_unknown_pairs, sample_unknown_pairs

    fingerprints = meta["settings"]["input_fingerprints"]["source_files_sha256"]
    for relative in ("src/mfgh_gda/splits.py", "src/mfgh_gda/experiments.py"):
        if sha256(root / relative) != fingerprints[relative]:
            raise ValueError(f"Original sampler changed; restore its archived version: {relative}")
    if len(folds) != 10 or meta["settings"]["crossfit_folds"] != 10:
        raise ValueError("Expected the original ten-fold full-data cross-fitting contract")
    n_diseases = association.shape[1]
    heldout_ids = np.concatenate([pair_linear_ids(np.vstack((test, invalid)), n_diseases)
                                 for _train, test, invalid in folds])
    genes, diseases = association.nonzero()
    known_ids = np.sort(genes * n_diseases + diseases)
    if not np.array_equal(np.sort(heldout_ids), known_ids):
        raise ValueError("Official calibration folds do not partition the full training labels")
    blocks = []
    for fold_index, (_train, test, invalid) in enumerate(folds):
        positives = np.vstack((test, invalid))
        sample_seed = int(meta["settings"]["seed"]) + fold_index + 1000
        excluded = set()
        uniform = sample_unknown_pairs(association, len(positives), seed=sample_seed, excluded=excluded)
        excluded.update(pair_linear_ids(uniform, n_diseases).tolist())
        for repeat in (1, 2):
            pairs = sample_same_disease_unknown_pairs(association, positives,
                                                       seed=sample_seed + 1009 * repeat, excluded=excluded)
            excluded.update(pair_linear_ids(pairs, n_diseases).tolist())
        blocks.append(np.asarray(sorted(excluded), dtype=np.int64))
        print(f"sampling_audit_fold={fold_index + 1}/10 unknown_rows={len(excluded)}", flush=True)
    if sum(len(block) for block in blocks) != 3 * len(known_ids):
        raise ValueError("Reconstructed supervised sample counts differ")
    history = meta["selection_history"]
    if history["calibration_positive_rows"] != len(known_ids) or history["calibration_rows"] != 4 * len(known_ids):
        raise ValueError("Exported calibration history differs from the replay contract")
    return np.unique(np.concatenate(blocks))


def prepare_external(*, ranking_dir, processed_dir, folds_path, clinvar_path, lore_lookup,
                     statement_cache, output_dir):
    from .splits import load_hergepred_folds

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_run_lock(output_dir):
        meta, association, _ranks = inspect_archive(ranking_dir, processed_dir)
        inputs = {"ranking_metadata": Path(ranking_dir) / "metadata.json",
                  "benchmark_metadata": Path(processed_dir) / "metadata.json",
                  "association": Path(processed_dir) / "association.npz", "official_folds": Path(folds_path),
                  "clinvar": Path(clinvar_path), "lore_lookup": Path(lore_lookup),
                  "statement_cache": Path(statement_cache)}
        print("checking_preparation_input_fingerprints", flush=True)
        hashes = {name: sha256(path) for name, path in inputs.items()}
        settings = meta["settings"]
        if hashes["lore_lookup"] != settings["lore_lookup_sha256"]:
            raise ValueError("LORE resource differs from the frozen rankings")
        if hashes["statement_cache"] != settings["statement_cache_sha256"]:
            raise ValueError("Statement resource differs from the frozen rankings")
        identity = {"version": VERSION, "input_sha256": hashes, "minimum_review_stars": 2,
                    "mapping": "exact single symbol, positive GeneID and single MedGen/UMLS CUI"}
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            previous = read_json(manifest_path)
            if previous["identity"] != identity:
                raise ValueError("External input changed; choose a new --output-dir")
            for name, digest in previous["output_sha256"].items():
                if sha256(output_dir / name) != digest:
                    raise ValueError(f"Prepared output changed: {name}")
            print(f"already_prepared={manifest_path}", flush=True)
            return previous
        rows, counts = parse_clinvar(clinvar_path, set(meta["genes"]), set(meta["diseases"]))
        data = SimpleNamespace(genes=meta["genes"], diseases=meta["diseases"])
        folds = load_hergepred_folds(folds_path, data)
        negative_ids = calibration_negative_ids(meta, association, folds)
        with np.load(lore_lookup, allow_pickle=False) as payload:
            lore_keys = np.unique(payload["gene_index"].astype(np.int64) * len(meta["diseases"])
                                  + payload["disease_index"].astype(np.int64))
        with np.load(statement_cache, allow_pickle=False) as payload:
            if int(payload["n_diseases"]) != len(meta["diseases"]):
                raise ValueError("Statement index dimensions differ")
            statement_keys = np.unique(payload["keys"][payload["n_statements"] > 0]).astype(np.int64)
        gene_index = {value: i for i, value in enumerate(meta["genes"])}
        disease_index = {value: i for i, value in enumerate(meta["diseases"])}
        genes, diseases = association.nonzero()
        known_ids = np.sort(genes * len(meta["diseases"]) + diseases)
        accepted, audit = [], []
        for row in rows:
            key = gene_index[row["gene_symbol"]] * len(meta["diseases"]) + disease_index[row["disease_id"]]
            status = "eligible"
            if contains(known_ids, key):
                status = "benchmark_known"
            elif contains(negative_ids, key):
                status = "supervised_unknown_sample"
            vector, statement = contains(lore_keys, key), contains(statement_keys, key)
            counts[status + "_pairs"] = counts.get(status + "_pairs", 0) + 1
            if status == "eligible":
                accepted.append(row)
                name = "eligible_direct_literature_pairs" if vector or statement else "eligible_no_direct_literature_pairs"
                counts[name] = counts.get(name, 0) + 1
            audit.append({**row, "eligibility": status, "has_lore_vector": int(vector),
                          "has_statement": int(statement)})
        write_tsv(output_dir / "external_pairs.tsv.gz", accepted, PAIR_FIELDS)
        write_tsv(output_dir / "pair_audit.tsv.gz", audit,
                  (*PAIR_FIELDS, "eligibility", "has_lore_vector", "has_statement"))
        cache_path = output_dir / "exposure_indices.npz"
        temporary = output_dir / "exposure_indices.tmp.npz"
        np.savez_compressed(temporary, training_negative_ids=negative_ids,
                            lore_keys=lore_keys, statement_keys=statement_keys)
        temporary.replace(cache_path)
        outputs = ("external_pairs.tsv.gz", "pair_audit.tsv.gz", "exposure_indices.npz")
        manifest = {"status": "complete", "identity": identity, "counts": counts,
                    "source_url": CLINVAR_URL, "input_paths": {k: str(p.resolve()) for k, p in inputs.items()},
                    "output_sha256": {name: sha256(output_dir / name) for name in outputs},
                    "sampler_replay": "seed + zero-based fold + 1000; one uniform and two same-disease blocks",
                    "scope": "external database labels; fixed literature resources; no temporal-cutoff claim",
                    "cohorts": list(COHORTS)}
        atomic_json(manifest_path, manifest)
        print(json.dumps(counts, ensure_ascii=False), flush=True)
        print(f"prepared={manifest_path}", flush=True)
        return manifest


def contains(sorted_ids, value):
    position = np.searchsorted(sorted_ids, value)
    return position < len(sorted_ids) and sorted_ids[position] == value


def ranked_metrics(ranks, candidates, positive_genes):
    """Restrict the saved order uniformly, then recompute ranks within that pool."""
    candidates = np.asarray(candidates, dtype=np.int64)
    positives = np.asarray(sorted(set(positive_genes)), dtype=np.int64)
    if not len(positives) or not np.isin(positives, candidates).all():
        raise ValueError("Every external positive must be in the prespecified candidate pool")
    if len(np.unique(candidates)) != len(candidates):
        raise ValueError("Duplicate candidate")
    source = np.asarray(ranks[candidates])
    if np.any(source < 1) or len(np.unique(source)) != len(source):
        raise ValueError("Invalid original ranks")
    ordered = candidates[np.argsort(source, kind="stable")]
    mapping = dict(zip(map(str, positives), [int(np.flatnonzero(ordered == gene)[0] + 1) for gene in positives]))
    block = {"candidate_count": int(len(candidates)), "positive_ranks": mapping}
    legacy = ranks_metrics(block, ks=(1, 10))
    ndcg = ndcg_from_positive_ranks(block["candidate_count"], mapping, ks=(10,))
    result = {metric: float(legacy[metric]) for metric in METRICS if metric != "NDCG@10"}
    result["NDCG@10"] = float(ndcg["NDCG@10"])
    return result, mapping


def paired_summary(left, right, *, repeats, seed):
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    if delta.ndim != 1 or not len(delta) or not np.isfinite(delta).all():
        raise ValueError("Invalid disease-paired values")
    if repeats < 2:
        raise ValueError("At least two bootstrap repetitions are required")
    rng = np.random.default_rng(seed)
    means = np.empty(repeats)
    for begin in range(0, repeats, 64):
        end = min(begin + 64, repeats)
        indices = rng.integers(0, len(delta), size=(end - begin, len(delta)))
        means[begin:end] = delta[indices].mean(axis=1)
    return {"mean_difference": float(delta.mean()),
            "CI95_low": float(np.quantile(means, .025)) if len(delta) > 1 else None,
            "CI95_high": float(np.quantile(means, .975)) if len(delta) > 1 else None, "diseases": len(delta),
            "positive_diseases": int((delta > 0).sum()), "negative_diseases": int((delta < 0).sum()),
            "zero_diseases": int((delta == 0).sum()), "bootstrap_repeats": repeats}


def candidate_pools(known, negative_genes, direct_genes):
    unseen = ~np.asarray(known, dtype=bool)
    unseen[list(negative_genes)] = False
    clean = unseen.copy()
    clean[list(direct_genes)] = False
    return dict(zip(COHORTS, (np.flatnonzero(unseen), np.flatnonzero(clean))))


def evaluate_external(*, ranking_dir, processed_dir, prepared_dir, output_dir,
                      repeats=10000, seed=20261111, smoke=False, check_only=False):
    meta, association, ranks = inspect_archive(ranking_dir, processed_dir)
    prepared_dir, output_dir = Path(prepared_dir), Path(output_dir)
    manifest = read_json(prepared_dir / "manifest.json")
    if manifest["status"] != "complete" or manifest["identity"]["version"] != VERSION:
        raise ValueError("External preparation is incomplete or incompatible")
    for name, digest in manifest["output_sha256"].items():
        if sha256(prepared_dir / name) != digest:
            raise ValueError(f"Prepared external data changed: {name}")
    for key, path in (("ranking_metadata", Path(ranking_dir) / "metadata.json"),
                      ("benchmark_metadata", Path(processed_dir) / "metadata.json"),
                      ("association", Path(processed_dir) / "association.npz")):
        if sha256(path) != manifest["identity"]["input_sha256"][key]:
            raise ValueError(f"Preparation and evaluation use different {key}")
    records = read_pairs(prepared_dir / "external_pairs.tsv.gz")
    if not records:
        raise ValueError("No eligible external associations after predefined quality/mapping filters")
    genes = {symbol: i for i, symbol in enumerate(meta["genes"])}
    diseases = {cui: i for i, cui in enumerate(meta["diseases"])}
    positives = defaultdict(set)
    for row in records:
        positives[diseases[row["disease_id"]]].add(genes[row["gene_symbol"]])
    print(f"external_diseases={len(positives)} external_pairs={len(records)} device=cpu frozen_ranks_only", flush=True)
    if check_only:
        return {"status": "inputs_verified", "diseases": len(positives), "pairs": len(records)}
    output_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_run_lock(output_dir):
        contract = {"version": VERSION, "prepared_manifest_sha256": sha256(prepared_dir / "manifest.json"),
                    "ranks_sha256": sha256(Path(ranking_dir) / "ranks.npy"), "repeats": repeats,
                    "seed": seed, "smoke": smoke, "cohorts": list(COHORTS),
                    "evaluator_sha256": sha256(Path(__file__))}
        contract_path = output_dir / "manifest.json"
        if contract_path.exists() and read_json(contract_path) != contract:
            raise ValueError("Evaluation settings or inputs changed; choose a new --output-dir")
        atomic_json(contract_path, contract)
        selected = sorted(positives)[:4] if smoke else sorted(positives)
        with np.load(prepared_dir / "exposure_indices.npz", allow_pickle=False) as payload:
            negative_ids = payload["training_negative_ids"]
            direct_ids = np.union1d(payload["lore_keys"], payload["statement_keys"])
        # Build per-disease lookup once, avoiding a scan over all literature keys for each query.
        n_diseases = len(meta["diseases"])
        negative_by_disease = defaultdict(set)
        direct_by_disease = defaultdict(set)
        for ids, target in ((negative_ids, negative_by_disease), (direct_ids, direct_by_disease)):
            for key in ids[np.isin(ids % n_diseases, selected)]:
                gene, disease = divmod(int(key), n_diseases)
                target[disease].add(gene)
        association = association.tocsc()
        rows, rank_rows = [], []
        for index, disease in enumerate(selected, 1):
            folder = output_dir / "queries"
            folder.mkdir(exist_ok=True)
            checkpoint = folder / f"disease_{disease:05d}.json"
            if checkpoint.exists():
                saved = read_json(checkpoint)
                if saved.get("contract") != contract or saved["disease_index"] != disease:
                    raise ValueError("Incompatible disease checkpoint")
            else:
                known = np.zeros(len(genes), dtype=bool)
                known[association.indices[association.indptr[disease]:association.indptr[disease + 1]]] = True
                original_candidates = np.flatnonzero(~known)
                pools = candidate_pools(known, negative_by_disease[disease], direct_by_disease[disease])
                query_rows, query_ranks = [], []
                for branch, model in enumerate(MODELS):
                    raw_ranks = np.asarray(ranks[branch, disease])
                    if np.any(raw_ranks[known] != 0) or not np.array_equal(
                            np.sort(raw_ranks[original_candidates]), np.arange(1, len(original_candidates) + 1)):
                        raise ValueError(f"Invalid original complete ranking: {model}, disease={disease}")
                    for cohort, pool in pools.items():
                        targets = sorted(positives[disease].intersection(pool.tolist()))
                        if not targets:
                            continue
                        metrics, positive_ranks = ranked_metrics(raw_ranks, pool, targets)
                        common = {"disease_index": disease, "disease_id": meta["diseases"][disease],
                                  "model": model, "cohort": cohort, "candidate_count": len(pool),
                                  "positive_count": len(targets)}
                        query_rows.append({**common, **metrics})
                        query_ranks.append({**common, "positive_ranks": positive_ranks})
                saved = {"contract": contract, "disease_index": disease,
                         "metrics": query_rows, "positive_ranks": query_ranks}
                atomic_json(checkpoint, saved)
            rows.extend(saved["metrics"])
            rank_rows.extend(saved["positive_ranks"])
            print(f"external_evaluated={index}/{len(selected)}", flush=True)
        summary = summarize_rows(rows, repeats=repeats, seed=seed)
        summary.update({"version": VERSION, "status": "complete", "smoke": smoke,
                        "publication_ready": not smoke, "models": list(MODELS),
                        "scope": manifest["scope"], "preparation_counts": manifest["counts"],
                        "metrics": list(METRICS), "training_performed": False,
                        "model_inference_performed": False, "sampled_negative_pairs_excluded": True})
        write_tsv(output_dir / "disease_metrics.tsv.gz", rows,
                  ("disease_index", "disease_id", "model", "cohort", "candidate_count", "positive_count", *METRICS))
        atomic_json(output_dir / "positive_ranks.json", {"rows": rank_rows})
        atomic_json(output_dir / "summary.json", summary)
        write_report(output_dir / "REPORT_zh.md", summary)
        print(f"saved={output_dir / 'summary.json'}", flush=True)
        return summary


def summarize_rows(rows, *, repeats, seed):
    means, contrasts = {}, []
    for cohort in COHORTS:
        blocks = {model: sorted((row for row in rows if row["cohort"] == cohort and row["model"] == model),
                                key=lambda row: row["disease_index"]) for model in MODELS}
        counts = {model: [row["disease_index"] for row in block] for model, block in blocks.items()}
        if any(counts[model] != counts[MODELS[0]] for model in MODELS):
            raise ValueError("Models were evaluated on different external diseases")
        if not blocks[MODELS[0]]:
            means[cohort] = {"status": "no_eligible_positive_diseases", "diseases": 0}
            continue
        means[cohort] = {"status": "complete", "diseases": len(blocks[MODELS[0]]),
                         "positive_pairs": sum(row["positive_count"] for row in blocks[MODELS[0]]),
                         "models": {model: {metric: float(np.mean([r[metric] for r in block]))
                                            for metric in METRICS} for model, block in blocks.items()}}
        for reference_index, reference in enumerate(MODELS[:2]):
            for metric_index, metric in enumerate(METRICS):
                result = paired_summary([r[metric] for r in blocks[MODELS[2]]],
                                        [r[metric] for r in blocks[reference]], repeats=repeats,
                                        seed=seed + reference_index * 100 + metric_index)
                contrasts.append({"cohort": cohort, "target": MODELS[2], "reference": reference,
                                  "metric": metric, **result})
    return {"cohorts": means, "paired_contrasts": contrasts,
            "aggregation": "equal disease macro average within each prespecified cohort; no cross-cohort AP comparison"}


def write_report(path, summary):
    lines = ["# 冻结模型的ClinVar外部关联验证", "",
             "外部标签为至少两星支持、唯一基因及唯一MedGen/UMLS疾病标识的致病或可能致病记录。",
             "基准已知关联及曾进入监督校准的未标注样本均从评价候选集合排除。",
             "文献资源保持冻结快照，当前分析评价跨数据库关联排序。", "",
             "第二组还从候选集合统一移除具有直接文献向量或对齐陈述的候选。两组分别按各自疾病集合汇总。", "",
             "|候选集合|疾病数|外部正例数|模型|AP|NDCG@10|MRR|P@1|R@10|HR@10|",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for cohort, result in summary["cohorts"].items():
        if result["status"] != "complete":
            lines.append(f"|{cohort}|0|0|无合格外部正例|||||||")
            continue
        for model, values in result["models"].items():
            cells = "|".join(f"{values[metric]:.6f}" for metric in METRICS)
            lines.append(f"|{cohort}|{result['diseases']}|{result['positive_pairs']}|{LABELS[model]}|{cells}|")
    lines += ["", "## 完整模型减参照的疾病配对差", "",
              "|候选集合|参照|指标|均值差|疾病自助法95%区间|", "|---|---|---|---:|---|"]
    for row in summary["paired_contrasts"]:
        interval = "疾病数不足，未估计区间"
        if row["CI95_low"] is not None:
            interval = f"[{row['CI95_low']:+.6f}, {row['CI95_high']:+.6f}]"
        lines.append(f"|{row['cohort']}|{LABELS[row['reference']]}|{row['metric']}|"
                     f"{row['mean_difference']:+.6f}|{interval}|")
    lines += ["", "每个外部基因–疾病关联计一次，变异条目数不作为正例权重。",
              "背景候选是未标注集合，指标描述对已收录外部关联的恢复。",
              "冻结排名在当前外部集合上不选参数或分支，全部六项指标及两个参照完整保留。",
              "快照检索日期和ClinVar分类/评定日期均未用作首次发现日期。"]
    if summary["smoke"]:
        lines += ["", "本文件来自冒烟运行，正式结果需使用全部合格疾病。"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
