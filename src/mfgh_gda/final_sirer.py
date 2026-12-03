"""Shared current-model calibration and ranking-array helpers."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from numpy.lib.format import open_memmap
from .experiments import CalibrationBatch

def concatenate_calibration_batches(
    batches: list[CalibrationBatch],
) -> CalibrationBatch:
    """Concatenate cross-fitted calibration batches without changing rows.

    Anchor and pair identifiers are namespaced per batch so downstream code
    cannot accidentally interpret equal fold-local identifiers as one group.
    """

    if not batches:
        raise ValueError("at least one calibration batch is required")
    width = batches[0].features.shape[1]
    if any(batch.features.ndim != 2 or batch.features.shape[1] != width for batch in batches):
        raise ValueError("calibration feature widths must match")
    anchor_blocks: list[np.ndarray] = []
    pair_blocks: list[np.ndarray] = []
    anchor_offset = 0
    pair_offset = 0
    for batch in batches:
        anchors = np.asarray(batch.anchor_ids, dtype=np.int64)
        pairs = np.asarray(batch.pair_ids, dtype=np.int64)
        anchor_blocks.append(anchors + anchor_offset)
        pair_blocks.append(pairs + pair_offset)
        anchor_offset += int(anchors.max()) + 1 if len(anchors) else 0
        pair_offset += int(pairs.max()) + 1 if len(pairs) else 0
    return CalibrationBatch(
        features=np.vstack([batch.features for batch in batches]).astype(
            np.float32, copy=False
        ),
        labels=np.concatenate([batch.labels for batch in batches]),
        gene_ids=np.concatenate([batch.gene_ids for batch in batches]),
        disease_ids=np.concatenate([batch.disease_ids for batch in batches]),
        pair_ids=np.concatenate(pair_blocks),
        anchor_ids=np.concatenate(anchor_blocks),
        sample_types=np.concatenate([batch.sample_types for batch in batches]),
        repeat_ids=np.concatenate([batch.repeat_ids for batch in batches]),
        descriptions=[
            f"crossfit_{fold + 1}:{description}"
            for fold, batch in enumerate(batches)
            for description in batch.descriptions
        ],
    )


def rank_unknown_scores(
    scores: np.ndarray,
    known_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one-based ranks and ordered unknown indices with stable ties."""

    values = np.asarray(scores, dtype=np.float64)
    known = np.asarray(known_mask, dtype=bool)
    if values.ndim != 1 or known.shape != values.shape:
        raise ValueError("scores and known_mask must be aligned vectors")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite before known pairs are masked")
    candidates = np.flatnonzero(~known)
    order = candidates[np.lexsort((candidates, -values[candidates]))]
    dtype = np.uint16 if len(values) <= np.iinfo(np.uint16).max else np.uint32
    ranks = np.zeros(len(values), dtype=dtype)
    ranks[order] = np.arange(1, len(order) + 1, dtype=dtype)
    return ranks, order


def create_archive_arrays(
    path: str | Path,
    *,
    model_count: int,
    disease_count: int,
    gene_count: int,
) -> tuple[np.memmap, np.memmap, np.memmap]:
    """Create resumable score/rank/completion arrays in an existing directory."""

    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    rank_dtype = np.uint16 if gene_count <= np.iinfo(np.uint16).max else np.uint32
    scores = open_memmap(
        root / "scores.npy",
        mode="w+",
        dtype=np.float32,
        shape=(model_count, disease_count, gene_count),
    )
    scores[:] = np.nan
    ranks = open_memmap(
        root / "ranks.npy",
        mode="w+",
        dtype=rank_dtype,
        shape=(model_count, disease_count, gene_count),
    )
    ranks[:] = 0
    completed = open_memmap(
        root / "completed.npy", mode="w+", dtype=np.bool_, shape=(disease_count,)
    )
    completed[:] = False
    scores.flush()
    ranks.flush()
    completed.flush()
    return scores, ranks, completed
