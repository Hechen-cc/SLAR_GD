"""Full-data fitting and prediction for the current rank256-only model."""

from dataclasses import dataclass

import numpy as np

from .final_sirer import concatenate_calibration_batches, create_archive_arrays, rank_unknown_scores
from .qrec_model import _fit_hgb
from .rank256_sirer import (
    MODEL_VERSION, RAW_COLUMNS, STRUCTURE_WIDTH, DIRECT_WIDTH, FULL_WIDTH, sirer_input,
)

STRUCTURE_MODEL = "hgb_structure_rank256"
CONCAT_MODEL = "hgb_lore_concat_rank256"
SIRER_MODEL = "hgb_lore_sirer_rank256"
FINAL_MODEL_NAMES = (STRUCTURE_MODEL, CONCAT_MODEL, SIRER_MODEL)
FINAL_MODEL_WIDTHS = {
    STRUCTURE_MODEL: STRUCTURE_WIDTH, CONCAT_MODEL: DIRECT_WIDTH, SIRER_MODEL: FULL_WIDTH,
}
ARCHIVE_VERSION = "rank256-sirer-ranking-v1"


@dataclass
class FittedRank256Export:
    models: dict
    history: dict

    def predict_branches(self, raw_features, lore_features, statement_counts):
        direct, full = sirer_input(raw_features, lore_features, statement_counts)
        inputs = {STRUCTURE_MODEL: full[:, :STRUCTURE_WIDTH], CONCAT_MODEL: direct, SIRER_MODEL: full}
        scores = {
            name: self.models[name].predict_proba(np.ascontiguousarray(inputs[name]))[:, 1].astype(np.float32)
            for name in FINAL_MODEL_NAMES
        }
        if any(not np.isfinite(values).all() for values in scores.values()):
            raise ValueError("non-finite rank256 model predictions")
        return scores


def fit_final_sirer_ranker(batch, lore_features, statement_counts, *, seed, progress=None):
    direct, full = sirer_input(batch.features, lore_features, statement_counts)
    labels = np.asarray(batch.labels, dtype=np.int8)
    if len(labels) != len(full):
        raise ValueError("calibration labels and features must align")
    inputs = {STRUCTURE_MODEL: full[:, :STRUCTURE_WIDTH], CONCAT_MODEL: direct, SIRER_MODEL: full}
    models = {}
    rows = np.arange(len(labels), dtype=np.int64)
    for name in FINAL_MODEL_NAMES:
        if progress:
            progress(f"fitting rank256 branch={name} input_width={inputs[name].shape[1]}")
        model_seed = int(seed) + (3001 if name == SIRER_MODEL else 3000)
        models[name] = _fit_hgb(np.ascontiguousarray(inputs[name]), labels, rows, model_seed)
    return FittedRank256Export(models=models, history={
        "version": ARCHIVE_VERSION, "model_version": MODEL_VERSION,
        "training_contract": (
            "all known edges contribute once as graph-held-out cross-fitted calibration positives; "
            "one PCA fitted on all known edges is shared by calibration and full-data inference; "
            "only the rank256 matrix-completion score enters each current-model branch"
        ),
        "raw_columns": list(RAW_COLUMNS), "matrix_prefix_ranks": [256],
        "model_names": list(FINAL_MODEL_NAMES), "model_widths": FINAL_MODEL_WIDTHS,
        "calibration_rows": len(labels), "calibration_positive_rows": int(np.sum(labels == 1)),
        "structure_seed": int(seed) + 3000, "direct_seed": int(seed) + 3000,
        "sirer_seed": int(seed) + 3001,
    })
