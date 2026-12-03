"""Current HGB-LORE-GDA input: rank-256 completion with 30 total features.

The historical Final-21 scorer remains a feature provider. Only six of its
columns enter this model; rank-1 through rank-128 scores are excluded from
both fitting and prediction. Historical 38-column experiments retain their
original implementation and result identities.
"""

from __future__ import annotations

import numpy as np

from .lore_features import LORE_FEATURE_COUNT, LORE_FEATURE_NAMES
from .sirer_evidence_audit import SUMMARY_FEATURE_NAMES, summary_features
from .v5_features import FINAL_21_FEATURE_NAMES


MODEL_VERSION = "sirer-rank256-30-v1"
RAW_COLUMNS = (5, 6, 7, 8, 17, 20)
REMOVED_RAW_COLUMNS = tuple(range(9, 17))
STRUCTURE_WIDTH = len(RAW_COLUMNS)
DIRECT_WIDTH = STRUCTURE_WIDTH + LORE_FEATURE_COUNT
FULL_WIDTH = DIRECT_WIDTH + len(SUMMARY_FEATURE_NAMES)
FEATURE_NAMES = (
    *(FINAL_21_FEATURE_NAMES[i] for i in RAW_COLUMNS),
    *LORE_FEATURE_NAMES,
    *SUMMARY_FEATURE_NAMES,
)
GROUP_COLUMNS = {
    "directional_propagation": (0, 1, 2, 3),
    "matrix_completion": (4,),
    "weighted_path": (5,),
    "literature_block": tuple(range(6, 23)),
    "statement_summary": tuple(range(23, 30)),
    "pmid_statistics": (23, 24),
    "semantic_composition": tuple(range(25, 30)),
}


def sirer_input(raw_features, lore_features, statement_counts):
    """Build the current 23-column direct and 30-column full inputs."""
    raw = np.asarray(raw_features, dtype=np.float32)
    lore = np.asarray(lore_features, dtype=np.float32)
    counts = np.asarray(statement_counts, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(FINAL_21_FEATURE_NAMES):
        raise ValueError("rank256 input requires the named Final-21 raw columns")
    if lore.ndim != 2 or lore.shape[1] != LORE_FEATURE_COUNT:
        raise ValueError("expected PCA16 plus the LORE coverage flag")
    if counts.ndim != 2 or counts.shape[1] != len(SUMMARY_FEATURE_NAMES):
        raise ValueError("expected seven raw statement count columns")
    if not len(raw) == len(lore) == len(counts):
        raise ValueError("raw, LORE, and statement rows must align")
    direct = np.ascontiguousarray(np.hstack((raw[:, RAW_COLUMNS], lore)), dtype=np.float32)
    full = np.ascontiguousarray(np.hstack((direct, summary_features(counts))), dtype=np.float32)
    if full.shape[1] != FULL_WIDTH or not np.isfinite(full).all():
        raise ValueError("rank256 model input must contain 30 finite columns")
    return direct, full


def keep_columns(removed_columns):
    removed = tuple(removed_columns)
    if len(set(removed)) != len(removed) or any(i < 0 or i >= FULL_WIDTH for i in removed):
        raise ValueError("invalid rank256 ablation column list")
    return tuple(i for i in range(FULL_WIDTH) if i not in removed)
