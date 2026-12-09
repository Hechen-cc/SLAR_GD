"""Fixed designs for semantic correspondence and association sparsity studies."""
from __future__ import annotations

import math
import statistics

import numpy as np

VERSION = "rank256-evidence-studies-v1"
PERMUTATION_REPEATS = 3
RETENTIONS = (1.0, 0.5, 0.25)
SECTIONS = ("all", "with_statement", "no_statement")
SEMANTIC_PLAN = {
    "repeats": PERMUTATION_REPEATS,
    "matching": ["disease", "exact_statement_count", "exact_unique_PMID_count", "vector_coverage"],
    "jointly_permuted_columns": [25, 26, 27, 28, 29],
    "do_not_stratify_by_label": True,
    "unmatched_rows": "unchanged; report coverage and actual changes",
    "null_models": "shuffle training semantics; evaluate retrained controls on original held-out features",
    "frozen_model_probe": "real model evaluated with matched-shuffled features; reliance analysis",
    "permutation_seeds_are_not_model_replicates": True,
}
SPARSITY_PLAN = {
    "retentions": list(RETENTIONS),
    "selection": "nested uniform subsets of original outer-training edges",
    "candidate_pool_and_known_filter": "fixed from the original outer-training edges",
    "rebuild_features_PCA_and_models": True,
    "public_literature": "fixed corpus; this is association sparsity, not temporal validation",
    "branches": {"structure": 6, "structure_lore": 23, "full": 30},
}


def grid(study):
    if study == "semantic":
        return [{"id": "full", "model": "full", "width": 30},
                {"id": "counts_only", "model": "counts_only", "width": 25}] + [
            {"id": f"train_shuffle_{i}", "model": f"train_shuffle_{i}", "width": 30, "repeat": i}
            for i in range(1, PERMUTATION_REPEATS + 1)
        ] + [{"id": f"frozen_shuffle_{i}", "model": "full", "width": 30, "repeat": i}
             for i in range(1, PERMUTATION_REPEATS + 1)]
    if study == "sparsity":
        return [{"id": k, "model": k, "width": v} for k, v in SPARSITY_PLAN["branches"].items()]
    raise ValueError(study)


def condition_id(retention):
    return f"retain_{round(100 * retention):03d}"


def retained_indices(n, retention, seed):
    if n < 20 or retention not in RETENTIONS:
        raise ValueError("unsupported sparse training pool")
    if retention == 1.0:
        return np.arange(n, dtype=np.int64)
    # Identical permutation for all retention levels makes the subsets nested.
    order = np.random.default_rng(np.random.SeedSequence([seed, 71001])).permutation(n)
    return np.sort(order[:max(20, int(n * retention))])


def matched_permutation(features, counts, diseases, *, seed, repeat, role, query=0):
    """Move the entire five-column block, preserving exact count/coverage strata.

    A uniform permutation may have fixed points. They and identical donor blocks
    are counted explicitly; no label is read to manufacture a stronger null.
    """
    x = np.asarray(features, dtype=np.float32)
    counts, diseases = np.asarray(counts), np.asarray(diseases)
    if x.ndim != 2 or x.shape[1] != 30 or counts.shape != (len(x), 7) or diseases.shape != (len(x),):
        raise ValueError("unaligned matched-permutation inputs")
    if not np.isfinite(x).all() or not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("invalid counts/features")
    eligible = np.flatnonzero(counts[:, 0] > 0)
    if np.any(counts[eligible, 1] < 1) or np.any(counts[eligible, 1] > counts[eligible, 0]):
        raise ValueError("invalid PMID/statement counts")
    donor = np.arange(len(x), dtype=np.int64)
    rng = np.random.default_rng(np.random.SeedSequence([seed, role, repeat, query]))
    exchangeable = groups = 0
    if len(eligible):
        keys = np.column_stack((diseases[eligible], counts[eligible, 0], counts[eligible, 1], x[eligible, 22]))
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        boundaries = np.r_[0, np.flatnonzero(np.diff(inverse[order])) + 1, len(order)]
        for begin, end in zip(boundaries[:-1], boundaries[1:]):
            rows = eligible[order[begin:end]]
            if len(rows) > 1:
                groups += 1
                exchangeable += len(rows)
                donor[rows] = rows[rng.permutation(len(rows))]
    result = x.copy()
    result[:, 25:30] = x[donor, 25:30]
    if not np.array_equal(result[:, :25], x[:, :25]):
        raise ValueError("permutation altered nonsemantic input")
    if np.any(diseases[donor] != diseases) or not np.array_equal(counts[donor, :2], counts[:, :2]) or not np.array_equal(x[donor, 22], x[:, 22]):
        raise ValueError("donor crossed a matching stratum")
    if not np.array_equal(result[counts[:, 0] == 0], x[counts[:, 0] == 0]):
        raise ValueError("missing-evidence input changed")
    history = {"rows": len(x), "statement_rows": len(eligible), "exchangeable_rows": exchangeable,
               "exchangeable_groups": groups, "donor_moved_rows": int(np.sum(donor != np.arange(len(x)))),
               "semantic_changed_rows": int(np.any(result[:, 25:] != x[:, 25:], axis=1).sum())}
    return result, history, donor


def ranks_metrics(block, ks=(1, 3, 10, 20, 50)):
    n, positives = block["candidate_count"], block["positive_ranks"]
    if type(n) is not int or n < 0 or not positives:
        raise ValueError("invalid ranked query")
    for rank in positives.values():
        if rank is not None and (type(rank) is not int or not 1 <= rank <= n):
            raise ValueError("invalid positive rank")
    ranks = sorted(v for v in positives.values() if v is not None)
    if len(set(ranks)) != len(ranks):
        raise ValueError("duplicate positive rank")
    size = len(positives)
    total = sum((i + 1) / rank for i, rank in enumerate(ranks))
    result = {"AP": total / size, "MRR": 1 / ranks[0] if ranks else 0.0}
    for k in ks:
        hits = sum(v <= k for v in ranks)
        ap = sum((i + 1) / rank for i, rank in enumerate(ranks) if rank <= k)
        p, r = hits / max(min(n, k), 1), hits / size
        result.update({f"AP@{k}": ap / size, f"APmin@{k}": ap / min(k, size),
                       f"P@{k}": p, f"R@{k}": r,
                       f"F1@{k}": 2 * p * r / (p + r) if p + r else 0.0,
                       f"HR@{k}": float(hits > 0)})
    return result


def metric_blocks(record):
    blocks = {"all": record}
    for section in ("with_statement", "no_statement"):
        block = record["subgroups"][section]
        if block["positive_ranks"]:
            blocks[section] = block
    return {section: ranks_metrics(block) for section, block in blocks.items()}


def validate_condition(report, contract, digest, fold, retention):
    from .sirer_parameter_sensitivity import validate_metrics
    if (report.get("contract_sha256") != digest or report.get("fold") != fold
            or report.get("retention") != retention or report.get("status") != "complete"
            or report.get("version") != VERSION or report.get("study") != contract["study"]):
        raise ValueError("incompatible study condition result")
    if set(report["settings"]) != {s["id"] for s in grid(contract["study"])}:
        raise ValueError("incomplete study settings")
    if report["queries"] < 1 or report["candidate_pairs"] < 1:
        raise ValueError("empty study evaluation")
    for sections in report["settings"].values():
        for section, metrics in sections.items():
            if metrics:
                validate_metrics(metrics)
            elif report["subgroup_counts"][section]:
                raise ValueError("missing nonempty subgroup metrics")


def summarize(reports, manifest):
    reports = sorted(reports, key=lambda r: r["fold"])
    study = manifest["contract"]["study"]
    conditions = (1.0,) if study == "semantic" else RETENTIONS
    rows = []
    for retention in conditions:
        cid = condition_id(retention)
        for setting in grid(study):
            for section in SECTIONS:
                blocks = [r["conditions"][cid]["settings"][setting["id"]][section] for r in reports]
                metrics = {metric: {"mean": statistics.mean(b[metric] for b in blocks),
                                    "std": statistics.stdev(b[metric] for b in blocks) if len(blocks) > 1 else 0.0,
                                    "fold_values": [b[metric] for b in blocks]}
                           for metric in blocks[0]} if blocks and all(blocks) else {}
                rows.append({"retention": retention, "setting": setting["id"], "section": section, "metrics": metrics})
    return {"version": VERSION, "study": study, "contract_sha256": manifest["contract_sha256"],
            "status": "complete" if len(reports) == manifest["folds_requested"] else "partial",
            "smoke": manifest["contract"]["smoke"], "folds_requested": manifest["folds_requested"],
            "folds_completed": len(reports), "completed_fold_ids": [r["fold"] for r in reports],
            "official_tenfold_complete": len(reports) == 10 and not manifest["contract"]["smoke"],
            "summary": rows, "fold_reports": reports,
            "selection_policy": "Fixed descriptive studies; no test-based model selection or replacement."}
