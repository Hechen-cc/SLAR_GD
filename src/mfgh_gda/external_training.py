"""Frozen external-cohort training for the final structural/literature model."""
from __future__ import annotations
import gc
from pathlib import Path
import joblib
import numpy as np
from .ndcg_postprocess import read_json, sha256
from .sirer_parameter_sensitivity import atomic_json
ROOT=Path(__file__).resolve().parents[2]
BRANCHES=("hgb_structure_rank256","hgb_lore_concat_rank256","hgb_lore_sirer_rank256")
def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)

def save_joblib(path, obj):
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(obj, temporary)
    temporary.replace(path)
    atomic_json(path.with_suffix(path.suffix + ".receipt.json"), {"sha256": sha256(path)})

def load_joblib(path):
    receipt = read_json(path.with_suffix(path.suffix + ".receipt.json"))
    if sha256(path) != receipt["sha256"]:
        raise ValueError(f"Training artifact changed: {path}")
    return joblib.load(path)

def train_rank256(*, root, anchor, exposure_path, seed, threads, folder, smoke=False):
    from .data import load_processed
    from .features import load_biological_views
    from .experiments import calibration_dataset, CalibrationBatch
    from .final_sirer import concatenate_calibration_batches
    from .lore_features import LoreProjector
    from .sirer_evidence_audit import load_statement_cache
    from .splits import load_hergepred_folds, pairs_to_matrix, positive_pairs
    from .v5_features import build_final21_scorer
    from .rank256_sirer import sirer_input, STRUCTURE_WIDTH
    from .rank256_export import FittedRank256Export
    from .qrec_model import _fit_hgb

    root, folder = Path(root), Path(folder)
    data = load_processed(root / "data/processed/hergepred")
    views = load_biological_views(root / "data/processed/hergepred/biological_views")
    folds = load_hergepred_folds(root / "data/raw/hergepred/dis_gene_cv10.json", data)
    sampler_seed = int(anchor["settings"]["seed"])
    lookup = root / "data/processed/lore/pair_embedding_lookup.npz"
    aggregate = load_statement_cache(root / "data/processed/lore/sirer_statement_cache.npz")
    projector = LoreProjector.load(lookup, n_diseases=data.n_diseases)
    pca_path = folder / "lore_pca.joblib"
    if pca_path.exists():
        payload = load_joblib(pca_path)
        projector.pca, projector.n_components = payload["pca"], int(payload["n_components"])
    else:
        positives = positive_pairs(data.association)
        projector.fit(positives[:, 0], positives[:, 1], seed=seed)
        save_joblib(pca_path, {"pca": projector.pca, "n_components": projector.n_components})
    model_path = folder / "rankers.joblib"
    if model_path.exists():
        fitted = load_joblib(model_path)
    else:
        blocks, lore_blocks, count_blocks = [], [], []
        row_fields = ("features", "labels", "gene_ids", "disease_ids", "pair_ids", "anchor_ids", "sample_types", "repeat_ids")
        for i, (train, test, invalid) in enumerate(folds[:1] if smoke else folds):
            checkpoint = folder / "calibration" / f"fold_{i + 1:02d}.npz"
            receipt = checkpoint.with_suffix(".json")
            if checkpoint.exists():
                if sha256(checkpoint) != read_json(receipt)["sha256"]:
                    raise ValueError("Calibration checkpoint changed")
                with np.load(checkpoint, allow_pickle=False) as z:
                    batch = CalibrationBatch(**{name: z[name] for name in row_fields}, descriptions=z["descriptions"].tolist())
                    lore_features, statement_counts = z["lore"], z["counts"]
            else:
                print(f"external_rank256 seed={seed} crossfit={i + 1}/{1 if smoke else 10} sampler_seed={sampler_seed}", flush=True)
                scorer = build_final21_scorer(pairs_to_matrix(train, data.association.shape), views,
                                              matrix_rank=16 if smoke else 256, hypergraph_rank=16 if smoke else 128,
                                              seed=seed + i)
                positives = np.vstack((test, invalid))
                if smoke:
                    positives = positives[:32]
                batch = calibration_dataset(scorer, data.association, positives, same_disease_repeats=2,
                                            seed=sampler_seed + i + 1000)
                lore_features = projector.transform(batch.gene_ids, batch.disease_ids)
                statement_counts = aggregate.lookup(batch.gene_ids, batch.disease_ids)
                atomic_npz(checkpoint, **{name: getattr(batch, name) if name != "sample_types" else batch.sample_types.astype(str)
                                         for name in row_fields}, descriptions=np.array(batch.descriptions),
                           lore=lore_features, counts=statement_counts)
                atomic_json(receipt, {"sha256": sha256(checkpoint), "sampler_seed": sampler_seed + i + 1000,
                                      "representation_seed": seed + i})
                del scorer
                gc.collect()
            blocks.append(batch)
            lore_blocks.append(lore_features)
            count_blocks.append(statement_counts)
        batch = concatenate_calibration_batches(blocks)
        if not smoke:
            with np.load(exposure_path, allow_pickle=False) as z:
                expected_negatives = z["training_negative_ids"]
            actual_ids = batch.gene_ids.astype(np.int64) * data.n_diseases + batch.disease_ids
            if not np.array_equal(np.unique(actual_ids[batch.labels == 0]), expected_negatives):
                raise ValueError("New seed changed original supervised background pairs")
            expected_positives = positive_pairs(data.association)
            expected_ids = np.sort(expected_positives[:, 0] * data.n_diseases + expected_positives[:, 1])
            if not np.array_equal(np.sort(actual_ids[batch.labels == 1]), expected_ids):
                raise ValueError("Full cross-fitting must contain every known label once")
        direct, full = sirer_input(batch.features, np.vstack(lore_blocks), np.vstack(count_blocks))
        inputs = {BRANCHES[0]: full[:, :STRUCTURE_WIDTH], BRANCHES[1]: direct, BRANCHES[2]: full}
        models = {}
        for name in BRANCHES:
            branch_path = folder / f"{name}.joblib"
            if branch_path.exists():
                models[name] = load_joblib(branch_path)
            else:
                print(f"external_rank256 seed={seed} fitting={name} width={inputs[name].shape[1]}", flush=True)
                fit_seed = int(seed) + (3001 if name == BRANCHES[2] else 3000)
                if smoke:
                    from .fusion import _base_models, balance_train_indices
                    model = _base_models(fit_seed, fast=True)["histogram_boosting"]
                    model.set_params(max_iter=2, early_stopping=False)
                    idx = balance_train_indices(np.arange(len(batch.labels)), batch.labels, fit_seed + 97)
                    model.fit(inputs[name][idx], batch.labels[idx])
                else:
                    model = _fit_hgb(np.ascontiguousarray(inputs[name]), batch.labels, np.arange(len(batch.labels)), fit_seed)
                models[name] = model
                save_joblib(branch_path, model)
        history = {"model_version": "sirer-rank256-30-v1", "model_seed": seed, "sampler_seed": sampler_seed,
                   "sample_ids_fixed": True, "input_widths": [6, 23, 30], "calibration_rows": len(batch.labels),
                   "positive_rows": int((batch.labels == 1).sum()), "training_kind": "smoke" if smoke else "full_benchmark",
                   "external_labels_used": False}
        fitted = FittedRank256Export(models=models, history=history)
        save_joblib(model_path, fitted)
        del batch, blocks, lore_blocks, count_blocks, direct, full, inputs
        gc.collect()
    final_scorer = build_final21_scorer(data.association, views, matrix_rank=16 if smoke else 256,
                                       hypergraph_rank=16 if smoke else 128, seed=seed)
    genes = np.arange(data.n_genes)

    def score(disease):
        diseases = np.full(data.n_genes, disease, dtype=np.int64)
        raw = final_scorer.pair_features(np.column_stack((genes, diseases)))
        values = fitted.predict_branches(raw, projector.transform(genes, diseases), aggregate.lookup(genes, diseases))
        final_scorer.clear_path_cache()
        return np.asarray([values[name] for name in BRANCHES])

    atomic_json(folder / "training.json", fitted.history)
    return BRANCHES, score, fitted.history
