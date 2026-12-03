"""PMID-level audit of raw LORE relation statements.

The released PMKB-CV knowledge graph stores one row per statement:

``D_id, G_id, P_id, relation``

with MeSH disease ids, NCBI gene ids, PubMed ids, and free-text relations.
This module aggregates those rows to disease–gene pairs after PMID-level
deduplication.  It does not impute missing semantics and does not change the
ranking model.  Unrecorded pairs are database absences, not confirmed
negatives.
"""

from __future__ import annotations

import csv
import gzip
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .lore_features import LORE_PCA_DIM, LoreProjector
from .ranking import aggregate_disease_rankings, disease_ranking_metrics


PROBE_MIN_MACRO_AP_DELTA = 0.01
SUMMARY_FEATURE_NAMES = (
    "log1p_unique_pmid",
    "statements_per_pmid",
    "causal_fraction",
    "associative_fraction",
    "uncertain_fraction",
    "negation_fraction",
    "contradiction",
)
PCA_ONLY = "pca16"
SUMMARY_ONLY = "pmid_statement_summary"
PCA_PLUS_SUMMARY = "pca16_plus_summary"
PROBE_MODEL_NAMES = (PCA_ONLY, SUMMARY_ONLY, PCA_PLUS_SUMMARY)

_NEGATION = re.compile(
    r"\b(?:not|no|without|unrelated|negative|fails?|failed)\b|"
    r"does not|do not|is not|are not|was not|were not",
    re.IGNORECASE,
)
_UNCERTAIN = re.compile(
    r"\b(?:may|might|possible|possibly|potential|potentially|suggests?|"
    r"putative|hypothes(?:is|ized)|unclear)\b",
    re.IGNORECASE,
)
_CAUSAL = re.compile(
    r"\b(?:caus(?:e|es|ed|ing)|mutations?|mutated|pathogenic|cosegregat\w*|"
    r"driver|loss[- ]of[- ]function)\b",
    re.IGNORECASE,
)
_ASSOCIATIVE = re.compile(
    r"\b(?:associat\w*|correlat\w*|linked|links|related|involved)\b",
    re.IGNORECASE,
)


def classify_relation(text: str) -> str:
    """Assign one heuristic bucket.  Negation and hedges are checked first.

    Buckets are provisional until the exported spot-check sample is reviewed.
    They are not a curated relation taxonomy.
    """

    statement = " ".join(str(text).split())
    if not statement:
        return "other"
    if _NEGATION.search(statement):
        return "negation"
    if _UNCERTAIN.search(statement):
        return "uncertain"
    if _CAUSAL.search(statement):
        return "causal"
    if _ASSOCIATIVE.search(statement):
        return "associative"
    return "other"


def normalize_mesh(value: str) -> str:
    text = str(value).strip().upper()
    if text.startswith("MESH:"):
        return text
    if text:
        return f"MESH:{text}"
    return ""


def load_symbol_to_entrez(path, symbols: set[str]) -> dict[str, int]:
    """Map HerGePred symbols to NCBI GeneID using official symbols only."""

    wanted = {str(symbol) for symbol in symbols}
    found: dict[str, int] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 11:
                continue
            symbol = parts[2]
            authority = parts[10]
            gene_id = int(parts[1])
            for name in (symbol, authority):
                if name in wanted and name not in found:
                    found[name] = gene_id
            if len(found) == len(wanted):
                break
    return found


def load_mesh_disease_maps(
    path, disease_index: dict[str, int]
) -> tuple[dict[str, int], dict[str, tuple[int, ...]], dict[str, int]]:
    """Separate MeSH ids that match one disease from ids that match several."""

    buckets: dict[str, set[int]] = defaultdict(set)
    with open(path, encoding="utf-8") as handle:
        header = handle.readline()
        if "MESH" not in header.upper():
            raise ValueError("cui_to_mesh.tsv must start with a CUI/MESH header")
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            cui, mesh = parts[0].strip(), normalize_mesh(parts[1])
            if cui in disease_index and mesh:
                buckets[mesh].add(int(disease_index[cui]))
    unique = {
        mesh: next(iter(indices))
        for mesh, indices in buckets.items()
        if len(indices) == 1
    }
    ambiguous = {
        mesh: tuple(sorted(indices))
        for mesh, indices in buckets.items()
        if len(indices) > 1
    }
    stats = {
        "mesh_ids_seen": int(len(buckets)),
        "unique_mesh_assigned": int(len(unique)),
        "ambiguous_mesh_ids": int(len(ambiguous)),
    }
    return unique, ambiguous, stats


@dataclass
class StatementAggregate:
    """Pair-level counts after collapsing repeated PMIDs."""

    n_diseases: int
    keys: np.ndarray
    n_statements: np.ndarray
    n_pmid: np.ndarray
    n_causal: np.ndarray
    n_associative: np.ndarray
    n_uncertain: np.ndarray
    n_negation: np.ndarray
    n_other: np.ndarray
    gene_degree: np.ndarray
    scan_stats: dict

    def lookup(self, gene_ids: np.ndarray, disease_ids: np.ndarray) -> np.ndarray:
        genes = np.asarray(gene_ids, dtype=np.int64)
        diseases = np.asarray(disease_ids, dtype=np.int64)
        if genes.shape != diseases.shape or genes.ndim != 1:
            raise ValueError("gene and disease ids must be aligned vectors")
        query = genes * np.int64(self.n_diseases) + diseases
        positions = np.searchsorted(self.keys, query)
        found = positions < len(self.keys)
        found &= self.keys[np.minimum(positions, len(self.keys) - 1)] == query
        width = 7
        output = np.zeros((len(query), width), dtype=np.float64)
        if found.any():
            output[found, 0] = self.n_statements[positions[found]]
            output[found, 1] = self.n_pmid[positions[found]]
            output[found, 2] = self.n_causal[positions[found]]
            output[found, 3] = self.n_associative[positions[found]]
            output[found, 4] = self.n_uncertain[positions[found]]
            output[found, 5] = self.n_negation[positions[found]]
            output[found, 6] = self.n_other[positions[found]]
        return output


def _empty_bucket() -> dict[str, int]:
    return {
        "statements": 0,
        "causal": 0,
        "associative": 0,
        "uncertain": 0,
        "negation": 0,
        "other": 0,
    }


def aggregate_aligned_rows(
    rows,
    *,
    n_genes: int,
    n_diseases: int,
    entrez_to_gene: dict[int, int],
    mesh_to_disease: dict[str, int],
    ambiguous_mesh: dict[str, tuple[int, ...]] | None = None,
    lookup_keys: set[int] | None = None,
    spotcheck_per_bucket: int = 30,
    spotcheck_seed: int = 20260826,
) -> tuple[StatementAggregate, list[dict]]:
    """Stream ``(mesh, entrez, pmid, relation)`` rows into pair counts.

    The same PMID on one disease–gene pair increments the statement count and
    the bucket count, but the PMID count only once.  Different PMIDs are
    source-separated; they are not claimed to be independent studies.
    """

    if n_genes < 1 or n_diseases < 1:
        raise ValueError("gene and disease dimensions must be positive")
    counts: dict[int, dict[str, int]] = {}
    pmids: dict[int, set[int]] = {}
    spot_seen = {name: 0 for name in ("causal", "associative", "uncertain", "negation", "other")}
    spot_kept: dict[str, list[dict]] = {name: [] for name in spot_seen}
    rng = np.random.default_rng(spotcheck_seed)
    stats = {
        "rows_scanned": 0,
        "rows_unmapped_gene": 0,
        "rows_ambiguous_or_unknown_mesh": 0,
        "rows_ambiguous_mesh_resolved_by_lookup": 0,
        "rows_aligned": 0,
        "rows_repeated_pmid": 0,
    }
    ambiguous = ambiguous_mesh or {}
    for mesh, entrez, pmid, relation in rows:
        stats["rows_scanned"] += 1
        gene = entrez_to_gene.get(int(entrez))
        mesh_id = normalize_mesh(mesh)
        disease = mesh_to_disease.get(mesh_id)
        resolved_by_lookup = False
        if disease is None and gene is not None and lookup_keys is not None:
            options = ambiguous.get(mesh_id, ())
            hits = [
                item
                for item in options
                if int(gene) * int(n_diseases) + int(item) in lookup_keys
            ]
            if len(hits) == 1:
                disease = int(hits[0])
                resolved_by_lookup = True
        bucket = classify_relation(relation)
        if gene is None:
            stats["rows_unmapped_gene"] += 1
            continue
        if disease is None:
            stats["rows_ambiguous_or_unknown_mesh"] += 1
            continue
        stats["rows_aligned"] += 1
        if resolved_by_lookup:
            stats["rows_ambiguous_mesh_resolved_by_lookup"] += 1
        key = int(gene) * int(n_diseases) + int(disease)
        record = counts.get(key)
        if record is None:
            record = _empty_bucket()
            counts[key] = record
            pmids[key] = set()
        record["statements"] += 1
        record[bucket] += 1
        pmid_value = int(pmid)
        if pmid_value in pmids[key]:
            stats["rows_repeated_pmid"] += 1
        else:
            pmids[key].add(pmid_value)
        sample = spot_kept[bucket]
        seen = spot_seen[bucket]
        spot_seen[bucket] = seen + 1
        payload = {
            "mesh": normalize_mesh(mesh),
            "entrez": int(entrez),
            "gene_index": int(gene),
            "disease_index": int(disease),
            "pmid": pmid_value,
            "relation": " ".join(str(relation).split()),
            "heuristic_bucket": bucket,
            "review_label": "",
        }
        if len(sample) < spotcheck_per_bucket:
            sample.append(payload)
        else:
            draw = int(rng.integers(0, seen + 1))
            if draw < spotcheck_per_bucket:
                sample[draw] = payload
    if not counts:
        raise ValueError("no relation rows aligned to a unique project pair")
    order = np.asarray(sorted(counts), dtype=np.int64)
    n_statements = np.asarray([counts[key]["statements"] for key in order], dtype=np.int32)
    n_pmid = np.asarray([len(pmids[key]) for key in order], dtype=np.int32)
    gene_degree = np.zeros(int(n_genes), dtype=np.int32)
    genes = order // np.int64(n_diseases)
    for gene in genes.tolist():
        gene_degree[gene] += 1
    aggregate = StatementAggregate(
        n_diseases=int(n_diseases),
        keys=order,
        n_statements=n_statements,
        n_pmid=n_pmid,
        n_causal=np.asarray([counts[key]["causal"] for key in order], dtype=np.int32),
        n_associative=np.asarray(
            [counts[key]["associative"] for key in order], dtype=np.int32
        ),
        n_uncertain=np.asarray(
            [counts[key]["uncertain"] for key in order], dtype=np.int32
        ),
        n_negation=np.asarray([counts[key]["negation"] for key in order], dtype=np.int32),
        n_other=np.asarray([counts[key]["other"] for key in order], dtype=np.int32),
        gene_degree=gene_degree,
        scan_stats=stats,
    )
    samples = [row for bucket in spot_kept.values() for row in bucket]
    return aggregate, samples


def iter_relation_csv(path):
    """Yield ``(mesh, entrez, pmid, relation)`` from a PMKB-CV CSV."""

    with open(path, encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError("relation CSV is empty")
        normalized = [item.strip().lower() for item in header]
        expected = {"d_id", "g_id", "p_id", "relation"}
        if expected.issubset(set(normalized)):
            index = {name: normalized.index(name) for name in expected}
        elif len(header) >= 4:
            index = {"d_id": 0, "g_id": 1, "p_id": 2, "relation": 3}
        else:
            raise ValueError("relation CSV must contain D_id, G_id, P_id, relation")
        for row in reader:
            if len(row) <= index["relation"]:
                continue
            relation = ",".join(row[index["relation"]:]).strip()
            yield (
                row[index["d_id"]].strip(),
                int(row[index["g_id"]]),
                int(row[index["p_id"]]),
                relation,
            )


def summary_features(table: np.ndarray) -> np.ndarray:
    """Turn raw pair counts into the fixed summary used by the probe."""

    values = np.asarray(table, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 7:
        raise ValueError("summary input must have shape [N, 7]")
    statements = values[:, 0]
    pmid = values[:, 1]
    causal = values[:, 2]
    associative = values[:, 3]
    uncertain = values[:, 4]
    negation = values[:, 5]
    safe_statements = np.maximum(statements, 1.0)
    output = np.column_stack(
        (
            np.log1p(pmid),
            np.divide(statements, np.maximum(pmid, 1.0)),
            causal / safe_statements,
            associative / safe_statements,
            uncertain / safe_statements,
            negation / safe_statements,
            ((negation > 0.0) & ((causal + associative) > 0.0)).astype(np.float64),
        )
    )
    output[statements <= 0.0] = 0.0
    if not np.isfinite(output).all():
        raise ValueError("summary features contain non-finite values")
    return output.astype(np.float32)


def coverage_report(
    aggregate: StatementAggregate,
    known_pairs: np.ndarray,
    *,
    n_genes: int,
) -> dict:
    """Report statement coverage without calling unrecorded pairs negatives."""

    known = np.asarray(known_pairs, dtype=np.int64)
    counts = aggregate.lookup(known[:, 0], known[:, 1])
    covered = counts[:, 0] > 0.0
    both_directions = (counts[:, 5] > 0.0) & ((counts[:, 2] + counts[:, 3]) > 0.0)
    return {
        "known_pairs": int(len(known)),
        "known_pairs_with_any_statement": int(covered.sum()),
        "known_pair_statement_rate": float(covered.mean()) if len(known) else 0.0,
        "known_pairs_with_support_and_negation": int(both_directions.sum()),
        "aligned_pairs": int(len(aggregate.keys)),
        "candidate_space_pairs": int(n_genes * aggregate.n_diseases),
        "aligned_pair_rate_in_candidate_space": float(
            len(aggregate.keys) / max(n_genes * aggregate.n_diseases, 1)
        ),
        "pmid_deduplicated": True,
        "independence_claim": (
            "PMID deduplication separates source rows. It does not establish "
            "that those publications are independent studies."
        ),
    }


def _exposure_bin(degree: np.ndarray) -> np.ndarray:
    values = np.asarray(degree, dtype=np.float64)
    bins = np.zeros(len(values), dtype=np.int8)
    if len(values) == 0:
        return bins
    edges = np.quantile(values, [0.25, 0.5, 0.75])
    bins[:] = np.digitize(values, edges, right=True)
    return bins


def _fit_logistic(features: np.ndarray, labels: np.ndarray, seed: int):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=500, solver="lbfgs", random_state=int(seed)),
    )
    model.fit(features, labels)
    return model


def _macro_ap_by_disease(
    scores: np.ndarray,
    diseases: np.ndarray,
    genes: np.ndarray,
    relevant: dict[int, set[int]],
) -> tuple[float, int]:
    reports = []
    for disease, genes_for_disease in relevant.items():
        rows = np.flatnonzero(diseases == disease)
        if len(rows) == 0 or not genes_for_disease:
            continue
        present = genes_for_disease & set(genes[rows].tolist())
        if not present:
            continue
        reports.append(
            disease_ranking_metrics(scores[rows], genes[rows], present, ks=(1, 10))
        )
    if not reports:
        return 0.0, 0
    return float(aggregate_disease_rankings(reports)["AP"]), int(len(reports))


def incremental_probe(
    aggregate: StatementAggregate,
    projector: LoreProjector,
    *,
    fit_pairs: np.ndarray,
    train_pairs: np.ndarray,
    test_pairs: np.ndarray,
    seed: int,
) -> dict:
    """Test whether statement summaries add ranking information beyond PCA-16.

    Training uses database-recorded outer-train pairs and exposure-bin-matched
    unrecorded covered pairs.  Those unrecorded pairs are contrast rows, not
    confirmed negatives.  Evaluation ranks covered candidates inside each
    held-out test disease.
    """

    fit = np.asarray(fit_pairs, dtype=np.int64)
    train = np.asarray(train_pairs, dtype=np.int64)
    test = np.asarray(test_pairs, dtype=np.int64)
    projector.fit(fit[:, 0], fit[:, 1], seed=seed)
    train_by_disease: dict[int, set[int]] = defaultdict(set)
    for gene, disease in train.tolist():
        train_by_disease[int(disease)].add(int(gene))
    test_relevant: dict[int, set[int]] = defaultdict(set)
    for gene, disease in test.tolist():
        test_relevant[int(disease)].add(int(gene))

    covered_genes: dict[int, list[int]] = defaultdict(list)
    for key in aggregate.keys.tolist():
        covered_genes[int(key % aggregate.n_diseases)].append(int(key // aggregate.n_diseases))

    rng = np.random.default_rng(seed)
    train_rows: list[tuple[int, int]] = []
    train_labels: list[int] = []
    for disease, positives in train_by_disease.items():
        candidates = covered_genes.get(disease, [])
        if len(candidates) < 2:
            continue
        genes = np.asarray(candidates, dtype=np.int64)
        degree = aggregate.gene_degree[genes]
        bins = _exposure_bin(degree)
        recorded = np.asarray([gene in positives for gene in genes.tolist()])
        for bin_id in np.unique(bins):
            members = np.flatnonzero(bins == bin_id)
            pos = members[recorded[members]]
            neg = members[~recorded[members]]
            take = min(len(pos), len(neg))
            if take == 0:
                continue
            chosen_pos = pos if len(pos) == take else rng.choice(pos, size=take, replace=False)
            chosen_neg = neg if len(neg) == take else rng.choice(neg, size=take, replace=False)
            for index in np.concatenate((chosen_pos, chosen_neg)).tolist():
                train_rows.append((int(genes[index]), int(disease)))
                train_labels.append(int(recorded[index]))
    if len(set(train_labels)) < 2:
        raise ValueError("probe training needs both recorded and unrecorded covered pairs")
    train_pairs_probe = np.asarray(train_rows, dtype=np.int64)
    labels = np.asarray(train_labels, dtype=np.int8)
    train_pca = projector.transform(train_pairs_probe[:, 0], train_pairs_probe[:, 1])[:, :LORE_PCA_DIM]
    train_summary = summary_features(
        aggregate.lookup(train_pairs_probe[:, 0], train_pairs_probe[:, 1])
    )
    feature_sets = {
        PCA_ONLY: train_pca,
        SUMMARY_ONLY: train_summary,
        PCA_PLUS_SUMMARY: np.hstack((train_pca, train_summary)),
    }
    models = {
        name: _fit_logistic(values, labels, seed)
        for name, values in feature_sets.items()
    }

    eval_rows: list[tuple[int, int]] = []
    eval_relevant: dict[int, set[int]] = {}
    for disease, positives in test_relevant.items():
        blocked = train_by_disease.get(disease, set())
        usable = [
            gene for gene in covered_genes.get(disease, []) if gene not in blocked
        ]
        present = {gene for gene in usable if gene in positives}
        if not present:
            continue
        eval_relevant[disease] = present
        eval_rows.extend((gene, disease) for gene in usable)
    if not eval_rows:
        raise ValueError("no held-out disease has a covered recorded positive")
    eval_pairs = np.asarray(eval_rows, dtype=np.int64)
    eval_pca = projector.transform(eval_pairs[:, 0], eval_pairs[:, 1])[:, :LORE_PCA_DIM]
    eval_summary = summary_features(aggregate.lookup(eval_pairs[:, 0], eval_pairs[:, 1]))
    eval_sets = {
        PCA_ONLY: eval_pca,
        SUMMARY_ONLY: eval_summary,
        PCA_PLUS_SUMMARY: np.hstack((eval_pca, eval_summary)),
    }
    scores = {
        name: models[name].predict_proba(eval_sets[name])[:, 1].astype(np.float64)
        for name in PROBE_MODEL_NAMES
    }
    macro = {}
    for name, values in scores.items():
        ap, n_diseases = _macro_ap_by_disease(
            values, eval_pairs[:, 1], eval_pairs[:, 0], eval_relevant
        )
        macro[name] = {"macro_AP": ap, "diseases": n_diseases}
    combined_delta = (
        macro[PCA_PLUS_SUMMARY]["macro_AP"] - macro[PCA_ONLY]["macro_AP"]
    )
    quartile = _quartile_deltas(
        scores[PCA_PLUS_SUMMARY],
        scores[PCA_ONLY],
        eval_pairs,
        eval_relevant,
        aggregate.gene_degree,
    )
    populated = [row for row in quartile if row["diseases"] > 0]
    positive_quartiles = sum(row["delta_AP"] >= 0.0 for row in populated)
    passed = bool(
        combined_delta >= PROBE_MIN_MACRO_AP_DELTA
        and len(populated) >= 2
        and positive_quartiles >= int(np.ceil(len(populated) / 2.0))
        and float(np.mean([row["delta_AP"] for row in populated])) > 0.0
    )
    return {
        "label_definition": (
            "recorded means present in the official fold matrix; unrecorded "
            "means absent. Unrecorded pairs are not confirmed negatives."
        ),
        "candidate_universe": (
            "genes with at least one aligned statement for that disease, "
            "after removing genes already recorded in the outer training fold"
        ),
        "training_rows": int(len(labels)),
        "training_recorded_rows": int(labels.sum()),
        "evaluation_pairs": int(len(eval_pairs)),
        "evaluation_diseases": int(len(eval_relevant)),
        "models": macro,
        "combined_minus_pca16_macro_AP": float(combined_delta),
        "summary_minus_pca16_macro_AP": float(
            macro[SUMMARY_ONLY]["macro_AP"] - macro[PCA_ONLY]["macro_AP"]
        ),
        "exposure_quartile_delta": quartile,
        "minimum_combined_delta": PROBE_MIN_MACRO_AP_DELTA,
        "automatic_probe_passed": passed,
        "global_aupr_on_probe_rows": {
            name: float(
                average_precision_score(
                    np.asarray(
                        [
                            int(gene in eval_relevant[int(disease)])
                            for gene, disease in eval_pairs.tolist()
                        ],
                        dtype=np.int8,
                    ),
                    values,
                )
            )
            for name, values in scores.items()
        },
    }


def _quartile_deltas(
    combined: np.ndarray,
    baseline: np.ndarray,
    pairs: np.ndarray,
    relevant: dict[int, set[int]],
    gene_degree: np.ndarray,
) -> list[dict]:
    rows = []
    degree = gene_degree[pairs[:, 0]]
    bins = _exposure_bin(degree)
    for bin_id in range(4):
        chosen = np.flatnonzero(bins == bin_id)
        if len(chosen) == 0:
            rows.append({"quartile": int(bin_id + 1), "diseases": 0, "delta_AP": 0.0})
            continue
        diseases = pairs[chosen, 1]
        genes = pairs[chosen, 0]
        subset_relevant = {}
        for disease, positives in relevant.items():
            present = {
                int(gene)
                for gene in genes[diseases == disease].tolist()
                if int(gene) in positives
            }
            if present:
                subset_relevant[disease] = present
        combined_ap, n_left = _macro_ap_by_disease(
            combined[chosen], diseases, genes, subset_relevant
        )
        baseline_ap, _ = _macro_ap_by_disease(
            baseline[chosen], diseases, genes, subset_relevant
        )
        rows.append(
            {
                "quartile": int(bin_id + 1),
                "diseases": int(n_left),
                "delta_AP": float(combined_ap - baseline_ap) if n_left else 0.0,
            }
        )
    return rows


def save_statement_cache(path, aggregate: StatementAggregate) -> None:
    """Store pair counts so the ranker does not rescan the relation CSV."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        n_diseases=np.asarray([aggregate.n_diseases], dtype=np.int64),
        n_genes=np.asarray([len(aggregate.gene_degree)], dtype=np.int64),
        keys=aggregate.keys,
        n_statements=aggregate.n_statements,
        n_pmid=aggregate.n_pmid,
        n_causal=aggregate.n_causal,
        n_associative=aggregate.n_associative,
        n_uncertain=aggregate.n_uncertain,
        n_negation=aggregate.n_negation,
        n_other=aggregate.n_other,
        gene_degree=aggregate.gene_degree,
    )


def load_statement_cache(path) -> StatementAggregate:
    payload = np.load(path)
    return StatementAggregate(
        n_diseases=int(payload["n_diseases"][0]),
        keys=np.asarray(payload["keys"], dtype=np.int64),
        n_statements=np.asarray(payload["n_statements"], dtype=np.int32),
        n_pmid=np.asarray(payload["n_pmid"], dtype=np.int32),
        n_causal=np.asarray(payload["n_causal"], dtype=np.int32),
        n_associative=np.asarray(payload["n_associative"], dtype=np.int32),
        n_uncertain=np.asarray(payload["n_uncertain"], dtype=np.int32),
        n_negation=np.asarray(payload["n_negation"], dtype=np.int32),
        n_other=np.asarray(payload["n_other"], dtype=np.int32),
        gene_degree=np.asarray(payload["gene_degree"], dtype=np.int32),
        scan_stats={"source": str(path)},
    )


def audit_decision(probe: dict) -> dict:
    """Gate SIRER model work on incremental information, not raw label association."""

    passed = bool(probe["automatic_probe_passed"])
    return {
        "automatic_probe_passed": passed,
        "manual_bucket_review_required": True,
        "sirer_ranker_allowed": False,
        "decision": (
            "design an independent SIRER fold-1 ranker only after this probe "
            "passes and the heuristic buckets are reviewed"
            if passed
            else "stop SIRER; statement summaries did not beat PCA-16 under the frozen probe gate"
        ),
        "semantic_claim_boundary": (
            "Uncovered candidates receive no generated relation vector. A "
            "unified ranker that sees both covered and uncovered rows is not "
            "claimed to reproduce a structure-only model on uncovered rows."
        ),
    }


__all__ = [
    "PROBE_MIN_MACRO_AP_DELTA",
    "SUMMARY_FEATURE_NAMES",
    "PROBE_MODEL_NAMES",
    "StatementAggregate",
    "classify_relation",
    "normalize_mesh",
    "load_symbol_to_entrez",
    "load_mesh_disease_maps",
    "aggregate_aligned_rows",
    "iter_relation_csv",
    "summary_features",
    "coverage_report",
    "incremental_probe",
    "save_statement_cache",
    "load_statement_cache",
    "audit_decision",
]
