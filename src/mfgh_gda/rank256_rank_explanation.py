"""Same-disease score-margin explanations of held-out positive genes.

This is a descriptive decomposition of frozen model scores, never AP gain,
causal effect, or a new ranking model. Unlabelled references are not negatives.
"""
from __future__ import annotations

import numpy as np

from .rank256_explainability import disease_macro, group_values

VERSION = "rank256-heldout-margin-explanation-v1"
ATTRIBUTE_LABELS = (
    "log1p(unique PMID count)", "Statements per unique PMID", "Causal wording fraction",
    "Associative wording fraction", "Uncertain wording fraction", "Negation wording fraction",
    "Opposing-cue indicator",
)
ATTRIBUTE_DEFINITIONS = {
    "column_23": "natural log(1 + unique PMID count)",
    "column_24": "statement count / max(unique PMID count, 1)",
    "columns_25_28": "causal / associative / uncertain / negation wording count divided by statement count",
    "column_29": "1 if negation_count > 0 and causal_count + associative_count > 0; otherwise 0",
    "column_29_original_name": "contradiction",
}


def make_query_plan(genes, relevant, probability, *, disease, fold, seed, k, reference_size, repeats):
    """Predefined label strata; no outcome-based exclusion of test positives."""
    genes = np.asarray(genes, dtype=np.int64)
    scores = np.asarray(probability, dtype=np.float32)
    relevant = set(map(int, relevant))
    if (genes.ndim != 1 or not len(genes) or scores.shape != genes.shape
            or not np.isfinite(scores).all() or np.any(np.diff(genes) <= 0)
            or min(k, reference_size, repeats) < 1):
        raise ValueError("Invalid candidate population or explanation design")
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(genes), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    positive = np.flatnonzero(np.isin(genes, list(relevant)))
    unlabelled = np.flatnonzero(~np.isin(genes, list(relevant)))
    references = []
    for repeat in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([seed, fold, int(disease), 8010, repeat]))
        references.append(np.sort(rng.choice(unlabelled, min(reference_size, len(unlabelled)), replace=False)).tolist())
    positives = []
    needed = set(i for r in references for i in r)
    for index in positive:
        rank = int(ranks[index])
        # Compare inclusion to the first excluded candidate, and a miss to the
        # last included candidate. The positive can never be its own comparator.
        boundary = int(order[k if rank <= k else k - 1]) if len(order) > k else None
        if boundary is not None:
            needed.add(boundary)
        needed.add(int(index))
        positives.append(dict(index=int(index), gene=int(genes[index]), rank=rank,
            stratum="top_k" if rank <= k else "below_k", boundary_index=boundary,
            boundary_gene=None if boundary is None else int(genes[boundary]),
            boundary_rank=None if boundary is None else int(ranks[boundary]),
            boundary_is_heldout_positive=None if boundary is None else int(genes[boundary]) in relevant,
            archived_probability_tie=False if boundary is None else bool(scores[index] == scores[boundary])))
    return dict(disease=int(disease), candidate_count=len(genes), relevant_count=len(relevant),
                rankable_positive_count=len(positives), unrankable_genes=sorted(relevant - set(map(int, genes))),
                unlabelled_pool_size=len(unlabelled), reference_indices=references,
                positives=positives, needed_indices=sorted(needed), k=k)


def remap_plan(plan, selected_indices, offset):
    """Map disease-local positions to rows in the saved feature snapshot."""
    mapping = {int(index): offset + i for i, index in enumerate(selected_indices)}
    return {**plan,
        "reference_rows": [[mapping[i] for i in repeat] for repeat in plan["reference_indices"]],
        "positives": [{**p, "row": mapping[p["index"]],
                        "boundary_row": None if p["boundary_index"] is None else mapping[p["boundary_index"]]}
                       for p in plan["positives"]]}


def contrast_records(plans, phi, raw, probability, fold):
    """Every contrast sums exactly to a within-model raw-score margin."""
    phi, raw, probability = map(np.asarray, (phi, raw, probability))
    if phi.ndim != 2 or phi.shape[1] != 30 or raw.shape != (len(phi),) or probability.shape != raw.shape:
        raise ValueError("Invalid attribution arrays for the contrast plan")
    records = []
    for plan in plans:
        for p in plan["positives"]:
            row = p["row"]
            common = dict(fold=fold, disease=plan["disease"], gene=p["gene"], rank=p["rank"],
                          stratum=p["stratum"], k=plan["k"], candidate_count=plan["candidate_count"])
            for repeat, references in enumerate(plan["reference_rows"]):
                if not references:
                    continue
                delta = phi[row] - phi[references].mean(axis=0)
                margin = float(raw[row] - raw[references].mean())
                records.append(dict(**common, kind="uniform_unlabelled_reference", repeat=repeat,
                    reference_count=len(references), comparator_gene=None, comparator_rank=None,
                    comparator_is_heldout_positive=None, archived_probability_tie=False,
                    probability_difference=float(probability[row] - probability[references].mean()),
                    raw_margin=margin, group_delta=group_values(delta[None, :])[0].tolist()))
            if p["boundary_row"] is not None:
                other = p["boundary_row"]
                delta = phi[row] - phi[other]
                records.append(dict(**common, kind="top_k_boundary", repeat=-1, reference_count=1,
                    comparator_gene=p["boundary_gene"], comparator_rank=p["boundary_rank"],
                    comparator_is_heldout_positive=p["boundary_is_heldout_positive"],
                    archived_probability_tie=p["archived_probability_tie"],
                    probability_difference=float(probability[row] - probability[other]),
                    raw_margin=float(raw[row] - raw[other]), group_delta=group_values(delta[None, :])[0].tolist()))
    for row in records:
        if not np.isclose(sum(row["group_delta"]), row["raw_margin"], atol=1e-7, rtol=1e-7):
            raise ValueError("Contrast attribution does not reconstruct the frozen raw-score margin")
    return records


def summarize_records(records, kind, stratum="all", repeat=None, tie_policy="all"):
    if tie_policy not in ("all", "non_tied", "tied"):
        raise ValueError("Unknown score-tie policy")
    selected = [r for r in records if r["kind"] == kind and (stratum == "all" or r["stratum"] == stratum)
                and (repeat is None or r["repeat"] == repeat)
                and (tie_policy == "all" or bool(r["archived_probability_tie"]) == (tie_policy == "tied"))]
    if not selected:
        return None
    # First average reference draws for each positive (not independent models),
    # then positives within disease, then give diseases equal weight.
    by_positive = {}
    for row in selected:
        by_positive.setdefault((row["disease"], row["gene"]), []).append(row)
    means, diseases = [], []
    for (disease, gene), rows in sorted(by_positive.items()):
        means.append(np.mean([r["group_delta"] + [r["raw_margin"]] for r in rows], axis=0))
        diseases.append(disease)
    mean = disease_macro(np.asarray(means), np.asarray(diseases))
    if not np.isclose(mean[:6].sum(), mean[6], atol=1e-7, rtol=1e-7):
        raise ValueError("Disease-macro contrast lost additivity")
    return dict(group_mean_delta=mean[:6].tolist(), mean_raw_margin=float(mean[6]),
                positive_count=len(by_positive), disease_count=len(set(diseases)), contrast_count=len(selected),
                probability_tie_pairs=sum(bool(r["archived_probability_tie"]) for r in selected))
