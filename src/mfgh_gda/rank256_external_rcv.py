"""Condition-confirmed ClinVar evaluation using a fixed, dual-review cohort.

The tabular snapshot discovers VCV P/LP >=2-star variants. Every accepted label
additionally needs its own exact, single-condition RCV P/LP >=2-star record.
Discovery may include multiple diseases per variant; VCV review never substitutes
for RCV review. No classifier fitting, inference or outcome-based cohort selection.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np

from .ndcg_postprocess import read_json, sha256
from .rank256_external_label_audit import fetch_vcv_batches
from .rank256_external_validation import (
    LABELS, METRICS, MODELS, PATHOGENIC, REVIEW_STARS, inspect_archive,
    contains, paired_summary, ranked_metrics, read_pairs, write_tsv,
)
from .sirer_parameter_sensitivity import atomic_json, exclusive_run_lock


VERSION = "rank256-external-clinvar-dual-rcv-v2"
TARGET_GROUPS = ("all_external_targets", "targets_without_direct_literature")
PAIR_FIELDS = ("disease_id", "gene_symbol", "gene_id", "variation_ids", "rcv_accessions",
               "max_rcv_review_stars", "has_lore_vector", "has_statement")


def protocol():
    return {
        "version": VERSION,
        "discovery": "GRCh38, exact benchmark symbol and positive single GeneID; VCV germline P/LP >=2 stars",
        "label": "current VCV single gene; exact single-condition RCV germline P/LP >=2 stars",
        "multiple_conditions": "retain multiple-condition variants during discovery; verify each RCV separately",
        "mapping": "exact benchmark gene symbol and MedGen/UMLS CUI; no fuzzy/ontology expansion",
        "exclusion": "remove known training pairs and replayed supervised background pairs uniformly",
        "candidate_pool": "all benchmark genes except known and supervised-background pairs for that disease",
        "secondary_targets": "no direct LORE vector or aligned statement; SAME full candidate pool as primary",
        "aggregation": "equal disease macro averages; no-positive queries omitted and counted",
        "selection": "no tuning of model, cohort, threshold, disease list or branch using evaluation scores",
        "primary_endpoint": "disease-macro AP; paired contrasts versus structure and structure+literature",
        "scope": "cross-database association recovery with fixed literature; no prospective or temporal-cutoff claim",
        "coverage": "dual-review ClinVar subset, not an exhaustive enumeration of all qualifying RCV records",
    }


def discover_variants(path, genes, diseases, excluded_ids):
    """The table is used for discovery, not for assigning condition-level labels."""
    n_diseases = len(diseases)
    gene_index = {symbol: i for i, symbol in enumerate(genes)}
    disease_index = {cui: i for i, cui in enumerate(diseases)}
    excluded = set(map(int, excluded_ids))
    records, counts = {}, Counter()
    csv.field_size_limit(16 * 1024 * 1024)
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"Assembly", "GeneSymbol", "GeneID", "VariationID", "PhenotypeIDS",
                    "ClinicalSignificance", "ReviewStatus"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("ClinVar table lacks discovery fields")
        for row in reader:
            counts["input_rows"] += 1
            if counts["input_rows"] % 2000000 == 0:
                print(f"rcv_discovery_rows={counts['input_rows']} candidate_variants={len(records)}", flush=True)
            if row["Assembly"].strip() not in {"GRCh38", "GRCh38.p14"}:
                counts["other_assembly"] += 1
                continue
            if (row["ClinicalSignificance"].strip().lower() not in PATHOGENIC
                    or REVIEW_STARS.get(row["ReviewStatus"].strip().lower(), 0) < 2):
                counts["outside_vcv_discovery_quality"] += 1
                continue
            symbol, gene_id, vid = (row[name].strip() for name in ("GeneSymbol", "GeneID", "VariationID"))
            if symbol not in gene_index or not gene_id.isdecimal() or int(gene_id) < 1 or not vid.isdecimal():
                counts["outside_single_exact_gene"] += 1
                continue
            # All mapped disease CUIs are retained here; CN/unmapped conditions are
            # resolved or rejected at the individual RCV, never hidden by intersection.
            cuis = set(re.findall(r"(?:MedGen|UMLS):(C\d+)\b", row["PhenotypeIDS"]))
            targets = []
            for cui in sorted(cuis.intersection(disease_index)):
                key = gene_index[symbol] * n_diseases + disease_index[cui]
                if key not in excluded:
                    targets.append((gene_id, symbol, cui))
                else:
                    counts["known_or_supervised_pair_occurrences"] += 1
            if not targets:
                continue
            item = records.setdefault(vid, {"variation_id": vid, "targets": set()})
            item["targets"].update(targets)
    for item in records.values():
        item["targets"] = sorted(item["targets"])
    counts["candidate_variants"] = len(records)
    counts["candidate_pairs"] = len({tuple(t) for item in records.values() for t in item["targets"]})
    return records, dict(counts)


def condition_confirmed_pairs(discovered, official_records):
    """Do not carry the variant-level review status onto a disease."""
    if set(discovered) != set(official_records):
        raise ValueError("Official condition verification is incomplete")
    pairs, audit, counts = {}, [], Counter()
    for vid, item in discovered.items():
        record = official_records[vid]
        genes = {tuple(value) for value in record["genes"]}
        targets = {tuple(value) for value in item["targets"]}
        if record["record_status"] != "current" or len(genes) != 1:
            counts["noncurrent_or_multigene_variants"] += 1
            continue
        gene_id, symbol = next(iter(genes))
        for rcv in record["rcvs"]:
            conditions = rcv["conditions"]
            if len(conditions) != 1:
                counts["multi_or_empty_condition_rcvs"] += 1
                continue
            condition = conditions[0]
            if condition["database"] not in {"MedGen", "UMLS"}:
                continue
            cui = condition["id"]
            if (gene_id, symbol, cui) not in targets:
                continue
            reason = "accepted"
            if rcv["germline_classification"].lower() not in PATHOGENIC:
                reason = "condition_not_germline_pathogenic"
            elif rcv["review_stars"] < 2:
                reason = "condition_review_below_two_stars"
            counts[reason + "_rcvs"] += 1
            audit.append({"disease_id": cui, "gene_symbol": symbol, "gene_id": gene_id,
                          "condition_name": condition["name"], "variation_id": vid,
                          "vcv_accession": record["vcv_accession"], "vcv_version": record["vcv_version"],
                          "rcv_accession": rcv["accession"], "rcv_version": rcv["version"],
                          "classification": rcv["germline_classification"],
                          "review_status": rcv["review_status"], "review_stars": rcv["review_stars"],
                          "eligibility": reason})
            if reason != "accepted":
                continue
            key = (cui, symbol)
            entry = pairs.setdefault(key, {"disease_id": cui, "gene_symbol": symbol, "gene_id": gene_id,
                                           "variants": set(), "rcvs": set(), "stars": 0})
            if entry["gene_id"] != gene_id:
                raise ValueError("An exact symbol maps to more than one GeneID")
            entry["variants"].add(vid)
            entry["rcvs"].add(f"{rcv['accession']}.{rcv['version']}")
            entry["stars"] = max(entry["stars"], rcv["review_stars"])
    accepted = [{"disease_id": p["disease_id"], "gene_symbol": p["gene_symbol"], "gene_id": p["gene_id"],
                 "variation_ids": ";".join(sorted(p["variants"], key=int)),
                 "rcv_accessions": ";".join(sorted(p["rcvs"])), "max_rcv_review_stars": p["stars"]}
                for _key, p in sorted(pairs.items())]
    counts.update({"eligible_pairs": len(accepted), "eligible_diseases": len({p["disease_id"] for p in accepted})})
    return accepted, audit, dict(counts)


def prepare_rcv(*, ranking_dir, processed_dir, original_prepared_dir, table_path,
                output_dir, batch_size=200, offline=False):
    meta, association, _ = inspect_archive(ranking_dir, processed_dir)
    original_prepared_dir, output_dir = Path(original_prepared_dir), Path(output_dir)
    if output_dir.resolve() == original_prepared_dir.resolve():
        raise ValueError("Use a separate v2 preparation directory")
    original = read_json(original_prepared_dir / "manifest.json")
    source_paths = {"ranking_metadata": Path(ranking_dir) / "metadata.json",
                    "benchmark_metadata": Path(processed_dir) / "metadata.json",
                    "association": Path(processed_dir) / "association.npz", "clinvar": Path(table_path)}
    for name, path in source_paths.items():
        if sha256(path) != original["identity"]["input_sha256"][name]:
            raise ValueError(f"Original frozen input changed: {name}")
    exposure_path = original_prepared_dir / "exposure_indices.npz"
    if sha256(exposure_path) != original["output_sha256"][exposure_path.name]:
        raise ValueError("Original supervision/literature exposure indices changed")
    with np.load(exposure_path, allow_pickle=False) as payload:
        negatives, lore, statements = (payload[name] for name in ("training_negative_ids", "lore_keys", "statement_keys"))
    g, d = association.nonzero()
    excluded = np.union1d(g.astype(np.int64) * len(meta["diseases"]) + d, negatives)
    identity = {"protocol": protocol(), "batch_size": batch_size,
                "source_sha256": sha256(Path(__file__)),
                "condition_parser_sha256": sha256(Path(__file__).with_name("rank256_external_label_audit.py")),
                "original_preparation_sha256": sha256(original_prepared_dir / "manifest.json"),
                "input_sha256": {name: sha256(path) for name, path in source_paths.items()},
                "exposure_sha256": sha256(exposure_path)}
    output_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_run_lock(output_dir):
        contract_path = output_dir / "protocol.json"
        if contract_path.exists() and read_json(contract_path) != identity:
            raise ValueError("Preparation protocol/input/source changed; choose a new output directory")
        atomic_json(contract_path, identity)  # fixed before any new outcome is read
        if (output_dir / "manifest.json").exists():
            manifest = read_json(output_dir / "manifest.json")
            for name, digest in manifest["output_sha256"].items():
                if sha256(output_dir / name) != digest:
                    raise ValueError(f"Prepared RCV output changed: {name}")
            return manifest
        discovery_path = output_dir / "discovery.json.gz"
        if discovery_path.exists():
            receipt = read_json(output_dir / "discovery_receipt.json")
            if sha256(discovery_path) != receipt["sha256"]:
                raise ValueError("Discovery cache changed")
            with gzip.open(discovery_path, "rt", encoding="utf-8") as stream:
                discovery = json.load(stream)
            discovery_counts = receipt["counts"]
        else:
            discovery, discovery_counts = discover_variants(table_path, meta["genes"], meta["diseases"], excluded)
            temporary = output_dir / "discovery.tmp.gz"
            with gzip.open(temporary, "wt", encoding="utf-8") as stream:
                json.dump(discovery, stream, ensure_ascii=False, separators=(",", ":"))
            temporary.replace(discovery_path)
            atomic_json(output_dir / "discovery_receipt.json", {"sha256": sha256(discovery_path), "counts": discovery_counts})
        if not discovery:
            raise ValueError("No variants satisfy the prespecified discovery rules")
        official = fetch_vcv_batches(discovery, output_dir / "official_xml", batch_size=batch_size, offline=offline)
        accepted, audit, counts = condition_confirmed_pairs(discovery, official)
        if not accepted:
            raise ValueError("No condition-confirmed external labels; no evaluation will be published")
        gene_index = {g: i for i, g in enumerate(meta["genes"])}
        disease_index = {d: i for i, d in enumerate(meta["diseases"])}
        literature_counts = Counter()
        for row in accepted:
            key = gene_index[row["gene_symbol"]] * len(disease_index) + disease_index[row["disease_id"]]
            if contains(excluded, key):
                raise ValueError("Accepted label overlaps supervised training")
            row["has_lore_vector"], row["has_statement"] = int(contains(lore, key)), int(contains(statements, key))
            literature_counts[bool(row["has_lore_vector"] or row["has_statement"])] += 1
        counts.update({"eligible_direct_literature_pairs": literature_counts[True],
                       "eligible_no_direct_literature_pairs": literature_counts[False],
                       "unique_genes": len({p["gene_symbol"] for p in accepted})})
        write_tsv(output_dir / "external_pairs.tsv.gz", accepted, PAIR_FIELDS)
        write_tsv(output_dir / "rcv_label_audit.tsv.gz", audit, tuple(audit[0]))
        (output_dir / "exposure_indices.npz").write_bytes(exposure_path.read_bytes())
        files = ("external_pairs.tsv.gz", "rcv_label_audit.tsv.gz", "exposure_indices.npz")
        xml_hashes = {path.name: sha256(path) for path in sorted((output_dir / "official_xml").glob("*.xml"))}
        receipt_hashes = {path.name: sha256(path) for path in sorted((output_dir / "official_xml").glob("*.receipt.json"))}
        manifest = {"status": "complete", "version": VERSION, "identity": identity,
                    "discovery_counts": discovery_counts, "counts": counts,
                    "output_sha256": {name: sha256(output_dir / name) for name in files},
                    "official_xml_sha256": xml_hashes, "retrieval_receipt_sha256": receipt_hashes,
                    "scope": protocol()["scope"]}
        atomic_json(output_dir / "manifest.json", manifest)
        print(json.dumps(counts, ensure_ascii=False), flush=True)
        print(f"prepared_rcv={output_dir}", flush=True)
        return manifest


def uniform_reference(candidate_count, target_count):
    """Exact expectations under a uniformly random permutation; no sampled runs."""
    n, m = int(candidate_count), int(target_count)
    if not 1 <= m <= n:
        raise ValueError("Invalid target count for a random-order reference")
    harmonic = float(np.sum(1. / np.arange(1, n + 1)))
    ap = harmonic / n + ((m - 1) * (n - harmonic) / (n * (n - 1)) if n > 1 else 0.)
    discount = 1. / np.log2(np.arange(2, min(n, 10) + 2))
    ndcg = m / n * float(discount.sum()) / float(discount[:min(m, 10)].sum())
    miss = 1.
    first_probability = m / n
    mrr = 0.
    for rank in range(1, n - m + 2):
        mrr += first_probability / rank
        if rank < n - m + 1:
            first_probability *= (n - rank - m + 1) / (n - rank)
    for step in range(min(10, n)):
        miss *= max(0, n - m - step) / (n - step)
    return {"AP": ap, "NDCG@10": ndcg, "MRR": mrr, "P@1": m / n,
            "R@10": min(10, n) / n, "HR@10": 1. - miss}


def summarize_evaluation(rows, repeats, seed):
    result, contrasts = {}, []
    for group in TARGET_GROUPS:
        blocks = {model: sorted([r for r in rows if r["target_group"] == group and r["model"] == model],
                                key=lambda r: r["disease_index"]) for model in (*MODELS, "uniform_random_expectation")}
        ids = [r["disease_index"] for r in blocks[MODELS[0]]]
        if any([r["disease_index"] for r in block] != ids for block in blocks.values()):
            raise ValueError("Comparison branches use different disease sets")
        if not ids:
            result[group] = {"diseases": 0, "positive_pairs": 0, "models": {}}
            continue
        result[group] = {"diseases": len(ids), "positive_pairs": sum(r["positive_count"] for r in blocks[MODELS[0]]),
                         "candidate_min": min(r["candidate_count"] for r in blocks[MODELS[0]]),
                         "candidate_max": max(r["candidate_count"] for r in blocks[MODELS[0]]),
                         "models": {model: {metric: float(np.mean([r[metric] for r in block])) for metric in METRICS}
                                    for model, block in blocks.items()}}
        for ri, reference in enumerate(MODELS[:2]):
            for mi, metric in enumerate(METRICS):
                paired = paired_summary([r[metric] for r in blocks[MODELS[2]]],
                                        [r[metric] for r in blocks[reference]], repeats=repeats,
                                        seed=seed + ri * 100 + mi)
                contrasts.append({"target_group": group, "reference": reference, "metric": metric, **paired})
    return {"target_groups": result, "paired_contrasts": contrasts}


def evaluate_rcv(*, ranking_dir, processed_dir, prepared_dir, output_dir, repeats=10000, seed=20261111):
    prepared_dir, output_dir = Path(prepared_dir), Path(output_dir)
    meta, association, ranks = inspect_archive(ranking_dir, processed_dir)
    manifest = read_json(prepared_dir / "manifest.json")
    if manifest.get("version") != VERSION or manifest.get("status") != "complete":
        raise ValueError("RCV preparation is incomplete or incompatible")
    for name, digest in manifest["output_sha256"].items():
        if sha256(prepared_dir / name) != digest:
            raise ValueError(f"Prepared data changed: {name}")
    for name, path in (("ranking_metadata", Path(ranking_dir) / "metadata.json"),
                       ("benchmark_metadata", Path(processed_dir) / "metadata.json"),
                       ("association", Path(processed_dir) / "association.npz")):
        if sha256(path) != manifest["identity"]["input_sha256"][name]:
            raise ValueError(f"Frozen input differs from preparation: {name}")
    pairs = read_pairs(prepared_dir / "external_pairs.tsv.gz")
    gi, di = ({v: i for i, v in enumerate(meta[name])} for name in ("genes", "diseases"))
    targets = {group: defaultdict(set) for group in TARGET_GROUPS}
    for row in pairs:
        g, d = gi[row["gene_symbol"]], di[row["disease_id"]]
        targets[TARGET_GROUPS[0]][d].add(g)
        if not int(row["has_lore_vector"]) and not int(row["has_statement"]):
            targets[TARGET_GROUPS[1]][d].add(g)
    diseases = sorted(targets[TARGET_GROUPS[0]])
    with np.load(prepared_dir / "exposure_indices.npz", allow_pickle=False) as payload:
        negatives = payload["training_negative_ids"]
    negative_by_disease = defaultdict(set)
    nd = len(di)
    for key in negatives[np.isin(negatives % nd, diseases)]:
        g, d = divmod(int(key), nd)
        negative_by_disease[d].add(g)
    association = association.tocsc()
    contract = {"version": VERSION, "prepared_manifest_sha256": sha256(prepared_dir / "manifest.json"),
                "ranks_sha256": sha256(Path(ranking_dir) / "ranks.npy"), "repeats": repeats, "seed": seed,
                "source_sha256": sha256(Path(__file__)), "target_groups": list(TARGET_GROUPS)}
    output_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_run_lock(output_dir):
        if (output_dir / "manifest.json").exists() and read_json(output_dir / "manifest.json") != contract:
            raise ValueError("Evaluation input/settings changed; use a new output directory")
        atomic_json(output_dir / "manifest.json", contract)
        rows, rank_rows = [], []
        for index, disease in enumerate(diseases, 1):
            checkpoint = output_dir / "queries" / f"disease_{disease:05d}.json"
            if checkpoint.exists():
                saved = read_json(checkpoint)
                if saved["contract"] != contract or saved["disease_index"] != disease:
                    raise ValueError("Incompatible disease checkpoint")
            else:
                known = np.zeros(len(gi), dtype=bool)
                known[association.indices[association.indptr[disease]:association.indptr[disease + 1]]] = True
                mask = ~known
                mask[list(negative_by_disease[disease])] = False
                candidates = np.flatnonzero(mask)
                query_rows, query_ranks = [], []
                for branch, model in enumerate(MODELS):
                    raw = np.asarray(ranks[branch, disease])
                    original = raw[~known]
                    if np.any(raw[known] != 0) or not np.array_equal(np.sort(original), np.arange(1, len(original) + 1)):
                        raise ValueError("Original frozen ranking is not a complete permutation")
                    for group in TARGET_GROUPS:
                        positive = targets[group].get(disease, set())
                        if not positive:
                            continue
                        values, mapping = ranked_metrics(raw, candidates, positive)
                        common = {"target_group": group, "model": model, "disease_index": disease,
                                  "disease_id": meta["diseases"][disease], "candidate_count": len(candidates),
                                  "positive_count": len(positive)}
                        query_rows.append({**common, **values})
                        query_ranks.append({**common, "positive_ranks": mapping})
                        if branch == 0:
                            query_rows.append({**common, "model": "uniform_random_expectation",
                                               **uniform_reference(len(candidates), len(positive))})
                saved = {"contract": contract, "disease_index": disease, "metrics": query_rows, "positive_ranks": query_ranks}
                atomic_json(checkpoint, saved)
            rows.extend(saved["metrics"])
            rank_rows.extend(saved["positive_ranks"])
            if index == 1 or index % 25 == 0 or index == len(diseases):
                print(f"external_rcv_diseases_evaluated={index}/{len(diseases)}", flush=True)
        summary = summarize_evaluation(rows, repeats, seed)
        summary.update({"status": "complete", "version": VERSION, "protocol": protocol(), "preparation_counts": manifest["counts"],
                        "training_performed": False, "model_inference_performed": False,
                        "secondary_candidate_pool": "identical to primary for every disease; only target subset changes",
                        "confidence_intervals": "pointwise disease-paired percentile bootstrap; not adjusted for multiple comparisons"})
        write_tsv(output_dir / "disease_metrics.tsv.gz", rows,
                  ("target_group", "model", "disease_index", "disease_id", "candidate_count", "positive_count", *METRICS))
        atomic_json(output_dir / "positive_ranks.json", {"rows": rank_rows})
        atomic_json(output_dir / "summary.json", summary)
        write_report(output_dir / "REPORT_zh.md", summary)
        print(f"saved={output_dir / 'summary.json'}", flush=True)
        return summary


def write_report(path, summary):
    labels = {**LABELS, "uniform_random_expectation": "均匀随机排序解析期望"}
    lines = ["# 疾病级确认的ClinVar外部关联排序", "", "本队列同时要求原始变异级及目标疾病对应RCV级胚系P/LP、至少两星。",
             "允许变异包含多个疾病，逐个核对RCV；每个疾病—基因关联只计一次。", "",
             "模型参数及排名保持冻结；已知关联及进入监督背景抽样的候选对统一排除。", "",
             "|目标集合|疾病数|关联数|分支|AP|NDCG@10|MRR|P@1|R@10|HR@10|",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for group, block in summary["target_groups"].items():
        for model, metrics in block["models"].items():
            cells = "|".join(f"{metrics[m]:.6f}" for m in METRICS)
            lines.append(f"|{group}|{block['diseases']}|{block['positive_pairs']}|{labels[model]}|{cells}|")
    lines += ["", "## 完整模型减参照", "", "|目标集合|参照|指标|均值差|疾病配对95%区间|", "|---|---|---|---:|---|"]
    for row in summary["paired_contrasts"]:
        ci = (f"[{row['CI95_low']:+.6f}, {row['CI95_high']:+.6f}]" if row["CI95_low"] is not None else "未估计")
        lines.append(f"|{row['target_group']}|{labels[row['reference']]}|{row['metric']}|{row['mean_difference']:+.6f}|{ci}|")
    lines += ["", "两类目标使用同一个疾病的同一完整候选列表。第二组只改变待恢复目标集合，不删除有文献的竞争候选。",
              "主目标为疾病宏AP；区间为逐项区间，其他五指标完整报告。随机排序为解析期望，不通过重复抽样挑选结果。",
              "这项实验评价冻结文献条件下的跨数据库关联恢复，不将检索或临床评定日期作为首次发现日期。",
              "本队列为VCV与RCV均满足门槛的预设子集，不声称覆盖ClinVar所有两星RCV。"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
