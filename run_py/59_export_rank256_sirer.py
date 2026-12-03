"""Retrain current rank256-only SIRER on all known edges and export unknown rankings.

The supervised calibration table is assembled by official-fold cross-fitting:
each known association contributes exactly once while absent from the graph
used to create its structural features.  One PCA fitted on all known training
associations is shared by calibration and final inference.  Final structural
features are rebuilt from all known associations.  Formal runs predict every
unknown disease-gene pair; ``--smoke`` uses one small calibration fold and four
diseases only.
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mfgh_gda.data import load_processed
from mfgh_gda.experiments import calibration_dataset
from mfgh_gda.features import load_biological_views
from mfgh_gda.rank256_export import (
    ARCHIVE_VERSION,
    FINAL_MODEL_NAMES,
    FINAL_MODEL_WIDTHS,
    concatenate_calibration_batches,
    create_archive_arrays,
    fit_final_sirer_ranker,
    rank_unknown_scores,
)
from mfgh_gda.rank256_sirer import RAW_COLUMNS, MODEL_VERSION
from mfgh_gda.ablation_checkpoint import run_fingerprints
from mfgh_gda.sirer_parameter_sensitivity import exclusive_run_lock
from mfgh_gda.lore_features import LoreProjector, resolve_lore_lookup
from mfgh_gda.sirer_evidence_audit import load_statement_cache
from mfgh_gda.splits import load_hergepred_folds, pairs_to_matrix, positive_pairs
from mfgh_gda.v5_features import build_final21_scorer


DEFAULT_OUTPUT = ROOT / "results/rank256_final_unknown_rankings"
SMOKE_OUTPUT = ROOT / "results/smoke_rank256_final_unknown_rankings"
DEFAULT_CACHE = ROOT / "data/processed/lore/sirer_statement_cache.npz"
SOURCE_FILES = (
    ROOT / "src/mfgh_gda/rank256_export.py",
    ROOT / "src/mfgh_gda/rank256_sirer.py",
    ROOT / "src/mfgh_gda/sirer_parameter_sensitivity.py",
    ROOT / "src/mfgh_gda/features.py",
    ROOT / "src/mfgh_gda/final_sirer.py",
    ROOT / "src/mfgh_gda/hgb_lore_sirer_ranker.py",
    ROOT / "src/mfgh_gda/hgb_joint_ablation_model.py",
    ROOT / "src/mfgh_gda/lore_features.py",
    ROOT / "src/mfgh_gda/sirer_evidence_audit.py",
    ROOT / "src/mfgh_gda/qrec_model.py",
    ROOT / "src/mfgh_gda/v5_features.py",
    ROOT / "src/mfgh_gda/experiments.py",
    Path(__file__),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lore-lookup", type=Path, default=None)
    parser.add_argument("--statement-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--flush-every", type=int, default=25)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.flush_every < 1:
        parser.error("flush-every must be positive")
    return args


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def sha256_files(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_official_crossfit(folds, association, n_diseases: int) -> None:
    expected = positive_pairs(association)
    observed = np.vstack(
        [np.vstack((test, invalid)) for _train, test, invalid in folds]
    )
    expected_ids = np.sort(expected[:, 0] * np.int64(n_diseases) + expected[:, 1])
    observed_ids = np.sort(observed[:, 0] * np.int64(n_diseases) + observed[:, 1])
    if len(expected_ids) != len(observed_ids) or not np.array_equal(
        expected_ids, observed_ids
    ):
        raise ValueError(
            "official test folds do not partition every processed known association"
        )
    for fold_number, (train, test, invalid) in enumerate(folds, start=1):
        held_out = np.vstack((test, invalid))
        train_ids = set((train[:, 0] * n_diseases + train[:, 1]).tolist())
        test_ids = set((held_out[:, 0] * n_diseases + held_out[:, 1]).tolist())
        if train_ids.intersection(test_ids):
            raise ValueError(f"official fold {fold_number} train/test overlap")


def build_crossfit_calibration(
    *, data, views, folds, aggregate, projector: LoreProjector, matrix_rank: int,
    hypergraph_rank: int, seed: int, smoke: bool,
):
    batches = []
    lore_blocks = []
    statement_blocks = []
    selected_folds = folds[:1] if smoke else folds
    for fold_index, (graph_positive, test_positive, invalid_positive) in enumerate(
        selected_folds
    ):
        fold_seed = seed + fold_index
        held_out_positive = np.vstack((test_positive, invalid_positive))
        positives = held_out_positive[:256] if smoke else held_out_positive
        print(
            f"crossfit_fold={fold_index + 1}/{len(selected_folds)} "
            f"graph_edges={len(graph_positive)} calibration_positives={len(positives)} "
            f"official_valid={len(test_positive)} official_invalid={len(invalid_positive)}",
            flush=True,
        )
        scorer = build_final21_scorer(
            pairs_to_matrix(graph_positive, data.association.shape),
            views,
            matrix_rank=matrix_rank,
            hypergraph_rank=hypergraph_rank,
            seed=fold_seed,
        )
        batch = calibration_dataset(
            scorer,
            data.association,
            positives,
            same_disease_repeats=2,
            seed=fold_seed + 1000,
        )
        batches.append(batch)
        lore_blocks.append(projector.transform(batch.gene_ids, batch.disease_ids))
        statement_blocks.append(aggregate.lookup(batch.gene_ids, batch.disease_ids))
        del scorer
        gc.collect()
    return (
        concatenate_calibration_batches(batches),
        np.vstack(lore_blocks).astype(np.float32, copy=False),
        np.vstack(statement_blocks),
    )


def _write_top_candidates(
    output: Path,
    metadata: dict,
    scores: np.ndarray,
    ranks: np.ndarray,
    *,
    top_k: int = 100,
) -> None:
    target = output / "top100.tsv.gz"
    temporary = output / "top100.tsv.gz.tmp"
    genes = metadata["genes"]
    diseases = metadata["diseases"]
    models = metadata["model_names"]
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "disease_index",
                "disease_id",
                "model",
                "rank",
                "gene_index",
                "gene_symbol",
                "score",
            ]
        )
        for disease_index, disease_id in enumerate(diseases):
            for model_index, model_name in enumerate(models):
                row_ranks = np.asarray(ranks[model_index, disease_index])
                chosen = np.flatnonzero((row_ranks > 0) & (row_ranks <= top_k))
                chosen = chosen[np.argsort(row_ranks[chosen], kind="stable")]
                for gene_index in chosen:
                    writer.writerow(
                        [
                            disease_index,
                            disease_id,
                            model_name,
                            int(row_ranks[gene_index]),
                            int(gene_index),
                            genes[int(gene_index)],
                            format(float(scores[model_index, disease_index, gene_index]), ".9g"),
                        ]
                    )
    temporary.replace(target)


def run_export(args) -> None:
    lookup_path = resolve_lore_lookup(args.lore_lookup)
    if lookup_path is None:
        raise SystemExit("pair_embedding_lookup.npz was not found")
    cache_path = args.statement_cache.resolve()
    if not cache_path.is_file():
        raise SystemExit(f"statement cache was not found: {cache_path}")
    output = (
        args.output_dir or (SMOKE_OUTPUT if args.smoke else DEFAULT_OUTPUT)
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "metadata.json"
    source_sha = sha256_files(SOURCE_FILES)
    matrix_rank = 16 if args.smoke else 256
    hypergraph_rank = 16 if args.smoke else 128

    data = load_processed(ROOT / "data/processed/hergepred")
    views = load_biological_views(ROOT / "data/processed/hergepred/biological_views")
    folds = load_hergepred_folds(
        ROOT / "data/raw/hergepred/dis_gene_cv10.json", data
    )
    _validate_official_crossfit(folds, data.association, data.n_diseases)
    aggregate = load_statement_cache(cache_path)
    if aggregate.n_diseases != data.n_diseases or len(aggregate.gene_degree) != data.n_genes:
        raise ValueError("statement cache dimensions do not match HerGePred")

    settings = {
        "model_version": MODEL_VERSION, "matrix_prefix_ranks": [256],
        "input_fingerprints": run_fingerprints(ROOT, Path(__file__), SOURCE_FILES, lookup_path, cache_path),
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "threads": int(args.threads),
        "matrix_rank": matrix_rank,
        "hypergraph_rank": hypergraph_rank,
        "crossfit_folds": 1 if args.smoke else 10,
        "prediction_diseases": min(4, data.n_diseases) if args.smoke else data.n_diseases,
        "raw_columns": list(RAW_COLUMNS),
        "model_widths": dict(FINAL_MODEL_WIDTHS),
        "source_sha256": source_sha,
        "data_source_sha256": data.source_sha256,
        "lore_lookup_sha256": file_sha256(lookup_path),
        "statement_cache_sha256": file_sha256(cache_path),
    }

    model_path = output / "fitted_rankers.joblib"
    pca_path = output / "lore_pca.joblib"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("format_version") != ARCHIVE_VERSION or metadata.get("settings") != settings:
            raise SystemExit(
                f"existing archive settings differ; choose a new output directory: {output}"
            )
        if metadata.get("status") == "complete":
            print(f"already_complete={output}", flush=True)
            return
        fitted = joblib.load(model_path)
        pca_payload = joblib.load(pca_path)
        final_projector = LoreProjector.load(
            lookup_path, n_diseases=data.n_diseases
        )
        final_projector.pca = pca_payload["pca"]
        final_projector.n_components = int(pca_payload["n_components"])
        scores = np.load(output / "scores.npy", mmap_mode="r+")
        ranks = np.load(output / "ranks.npy", mmap_mode="r+")
        completed = np.load(output / "completed.npy", mmap_mode="r+")
        print(f"resuming_rank_export={int(np.sum(completed))}", flush=True)
    else:
        started = time.perf_counter()
        final_projector = LoreProjector.load(
            lookup_path, n_diseases=data.n_diseases
        )
        all_positive = positive_pairs(data.association)
        final_projector.fit(all_positive[:, 0], all_positive[:, 1], seed=args.seed)
        with threadpool_limits(limits=args.threads):
            batch, lore_calibration, statement_calibration = build_crossfit_calibration(
                data=data,
                views=views,
                folds=folds,
                aggregate=aggregate,
                projector=final_projector,
                matrix_rank=matrix_rank,
                hypergraph_rank=hypergraph_rank,
                seed=args.seed,
                smoke=args.smoke,
            )
            fitted = fit_final_sirer_ranker(
                batch,
                lore_calibration,
                statement_calibration,
                seed=args.seed,
                progress=lambda message: print(message, flush=True),
            )
        del batch, lore_calibration, statement_calibration
        gc.collect()
        artifacts = (
            (model_path, fitted),
            (
                pca_path,
                {
                    "pca": final_projector.pca,
                    "n_components": final_projector.n_components,
                },
            ),
        )
        for path, value in artifacts:
            temporary = path.with_suffix(path.suffix + ".tmp")
            joblib.dump(value, temporary)
            temporary.replace(path)
        scores, ranks, completed = create_archive_arrays(
            output,
            model_count=len(FINAL_MODEL_NAMES),
            disease_count=int(settings["prediction_diseases"]),
            gene_count=data.n_genes,
        )
        metadata = {
            "format_version": ARCHIVE_VERSION,
            "status": "ranking",
            "experiment_kind": "smoke_only" if args.smoke else "final_full_retrain",
            "candidate_contract": (
                "all genes in the processed HerGePred universe, with every known "
                "association excluded per disease; rank 0 and score NaN mark known pairs"
            ),
            "training_contract": fitted.history["training_contract"],
            "model_names": list(FINAL_MODEL_NAMES),
            "genes": list(data.genes),
            "diseases": list(data.diseases[: int(settings["prediction_diseases"])]),
            "settings": settings,
            "selection_history": fitted.history,
            "known_associations": int(data.association.nnz),
            "created_elapsed_seconds": float(time.perf_counter() - started),
        }
        atomic_json(metadata_path, metadata)

    print("building_final_full_graph", flush=True)
    with threadpool_limits(limits=args.threads):
        final_scorer = build_final21_scorer(
            data.association,
            views,
            matrix_rank=matrix_rank,
            hypergraph_rank=hypergraph_rank,
            seed=args.seed,
        )
        association_csc = data.association.tocsc()
        gene_ids = np.arange(data.n_genes, dtype=np.int64)
        disease_limit = int(settings["prediction_diseases"])
        prediction_started = time.perf_counter()
        for disease in range(disease_limit):
            if completed[disease]:
                continue
            disease_ids = np.full(data.n_genes, disease, dtype=np.int64)
            pairs = np.column_stack((gene_ids, disease_ids))
            raw = final_scorer.pair_features(pairs)
            lore = final_projector.transform(gene_ids, disease_ids)
            counts = aggregate.lookup(gene_ids, disease_ids)
            branch_scores = fitted.predict_branches(raw, lore, counts)
            start, stop = association_csc.indptr[disease], association_csc.indptr[disease + 1]
            known = np.zeros(data.n_genes, dtype=bool)
            known[association_csc.indices[start:stop]] = True
            for model_index, model_name in enumerate(FINAL_MODEL_NAMES):
                values = branch_scores[model_name]
                branch_ranks, _order = rank_unknown_scores(values, known)
                stored = values.copy()
                stored[known] = np.nan
                scores[model_index, disease] = stored
                ranks[model_index, disease] = branch_ranks
            completed[disease] = True
            final_scorer.clear_path_cache()
            if (
                (disease + 1) % args.flush_every == 0
                or disease == 0
                or disease + 1 == disease_limit
            ):
                scores.flush()
                ranks.flush()
                completed.flush()
                print(
                    f"ranked_diseases={int(np.sum(completed[:disease_limit]))}/{disease_limit}",
                    flush=True,
                )
            del raw, lore, counts, branch_scores
    scores.flush()
    ranks.flush()
    completed.flush()
    if not bool(np.all(completed[:disease_limit])):
        raise RuntimeError("ranking archive completion bitmap is incomplete")
    _write_top_candidates(output, metadata, scores, ranks)
    metadata["status"] = "complete"
    metadata["ranked_diseases"] = disease_limit
    metadata["unknown_candidate_pairs"] = int(
        np.sum(np.asarray(ranks[0, :disease_limit]) > 0)
    )
    metadata["prediction_elapsed_seconds"] = float(
        time.perf_counter() - prediction_started
    )
    metadata["result_boundary"] = (
        "The three branches are frozen comparators. Rankings are hypotheses, "
        "not validated associations. Smoke archives are never valid for biology."
    )
    atomic_json(metadata_path, metadata)
    print(f"saved={output}", flush=True)


def main():
    args = parse_args()
    output = (args.output_dir or (SMOKE_OUTPUT if args.smoke else DEFAULT_OUTPUT)).resolve()
    results_root = (ROOT / "results").resolve()
    if output == results_root or not output.is_relative_to(results_root):
        raise SystemExit("--output-dir must be a dedicated directory below project results/")
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "metadata.json").exists() and any(p.name != ".run.lock" for p in output.iterdir()):
        raise SystemExit("Nonempty directory without metadata; choose a new --output-dir")
    with exclusive_run_lock(output), threadpool_limits(limits=args.threads):
        run_export(args)


if __name__ == "__main__":
    main()
