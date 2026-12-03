"""跨实验复用的校准样本设计和折间汇总工具。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .model import MFGHScorer
from .splits import (
    pair_linear_ids,
    sample_high_score_same_disease_unknown_pairs,
    sample_same_disease_unknown_pairs,
    sample_unknown_pairs,
)

SAMPLE_POSITIVE = "positive"
SAMPLE_UNIFORM = "uniform"
SAMPLE_SAME_DISEASE = "same_disease"
SAMPLE_HIGH_SCORE = "high_score_same_disease"


@dataclass(frozen=True)
class CalibrationBatch:
    """一份未复制的校准样本，供分组划分和后续 BPR 配对使用。

    正样本只保留一份；均匀未知使用独立 anchor_id；同疾病未知与对应正
    关联共享 anchor_id。features/labels 的行顺序与其余编号数组一致。
    """

    features: np.ndarray
    labels: np.ndarray
    gene_ids: np.ndarray
    disease_ids: np.ndarray
    pair_ids: np.ndarray
    anchor_ids: np.ndarray
    sample_types: np.ndarray
    repeat_ids: np.ndarray
    descriptions: list[str]

    def __iter__(self):
        """兼容旧的 features, labels, descriptions 解包。"""

        yield self.features
        yield self.labels
        yield self.descriptions


def _stack_block(
    *,
    features: np.ndarray,
    pairs: np.ndarray,
    pair_ids: np.ndarray,
    anchor_ids: np.ndarray,
    sample_type: str,
    repeat_id: int,
    label: int,
) -> dict[str, np.ndarray | str]:
    """把一组候选整理成可拼接的校准块。"""

    count = len(pairs)
    return {
        "features": features,
        "pairs": np.asarray(pairs, dtype=np.int64),
        "pair_ids": np.asarray(pair_ids, dtype=np.int64),
        "anchor_ids": np.asarray(anchor_ids, dtype=np.int64),
        "sample_types": np.full(count, sample_type, dtype=object),
        "repeat_ids": np.full(count, repeat_id, dtype=np.int16),
        "labels": np.full(count, label, dtype=np.int8),
    }


def calibration_dataset(
    scorer: MFGHScorer,
    full_association: sparse.csr_matrix,
    positive_pairs: np.ndarray,
    *,
    same_disease_repeats: int = 3,
    high_score_same_disease_repeats: int = 0,
    seed: int,
    feature_index: Iterable[int] | None = None,
) -> CalibrationBatch:
    """构造不重复的校准特征、标签和分组编号。

    正样本不再预先复制。类别平衡改由融合器在内层训练折内过采样完成。
    后续未知采样会排除已经占用的线性编号，避免跨块抽到同一未知对。
    """

    positive_pairs = np.asarray(positive_pairs, dtype=np.int64)
    n_diseases = int(full_association.shape[1])
    n_positive = len(positive_pairs)
    columns = None if feature_index is None else tuple(feature_index)

    def slice_features(block: np.ndarray) -> np.ndarray:
        """按消融列下标切特征，未指定时保持完整 22 维。"""

        if columns is None:
            return block
        return block[:, columns]

    excluded: set[int] = set()
    positive_features = slice_features(scorer.pair_features(positive_pairs))
    positive_ids = pair_linear_ids(positive_pairs, n_diseases)
    positive_anchors = np.arange(n_positive, dtype=np.int64)
    blocks = [
        _stack_block(
            features=positive_features,
            pairs=positive_pairs,
            pair_ids=positive_ids,
            anchor_ids=positive_anchors,
            sample_type=SAMPLE_POSITIVE,
            repeat_id=0,
            label=1,
        )
    ]
    descriptions = ["positives"]

    uniform_pairs = sample_unknown_pairs(
        full_association, n_positive, seed=seed, excluded=excluded
    )
    uniform_ids = pair_linear_ids(uniform_pairs, n_diseases)
    excluded.update(int(value) for value in uniform_ids.tolist())
    blocks.append(
        _stack_block(
            features=slice_features(scorer.pair_features(uniform_pairs)),
            pairs=uniform_pairs,
            pair_ids=uniform_ids,
            anchor_ids=n_positive + np.arange(n_positive, dtype=np.int64),
            sample_type=SAMPLE_UNIFORM,
            repeat_id=0,
            label=0,
        )
    )
    descriptions.append("uniform_unknown")

    for repeat in range(same_disease_repeats):
        pairs = sample_same_disease_unknown_pairs(
            full_association,
            positive_pairs,
            seed=seed + 1009 * (repeat + 1),
            excluded=excluded,
        )
        pair_ids = pair_linear_ids(pairs, n_diseases)
        excluded.update(int(value) for value in pair_ids.tolist())
        blocks.append(
            _stack_block(
                features=slice_features(scorer.pair_features(pairs)),
                pairs=pairs,
                pair_ids=pair_ids,
                anchor_ids=positive_anchors,
                sample_type=SAMPLE_SAME_DISEASE,
                repeat_id=repeat + 1,
                label=0,
            )
        )
        descriptions.append(f"same_disease_unknown_{repeat + 1}")

    for repeat in range(high_score_same_disease_repeats):
        pairs = sample_high_score_same_disease_unknown_pairs(
            full_association,
            positive_pairs,
            scorer.matrix_gene,
            scorer.matrix_disease,
            factor_count=32,
            block_index=repeat,
            excluded=excluded,
        )
        pair_ids = pair_linear_ids(pairs, n_diseases)
        overlap = excluded.intersection(int(value) for value in pair_ids.tolist())
        if overlap:
            raise ValueError("high-score unknown pairs collided with earlier samples")
        excluded.update(int(value) for value in pair_ids.tolist())
        blocks.append(
            _stack_block(
                features=slice_features(scorer.pair_features(pairs)),
                pairs=pairs,
                pair_ids=pair_ids,
                anchor_ids=positive_anchors,
                sample_type=SAMPLE_HIGH_SCORE,
                repeat_id=repeat + 1,
                label=0,
            )
        )
        descriptions.append(f"high_score_same_disease_unknown_{repeat + 1}")

    pair_ids = np.concatenate([block["pair_ids"] for block in blocks])
    if len(np.unique(pair_ids)) != len(pair_ids):
        raise ValueError("calibration pairs are not unique across sampling blocks")
    return CalibrationBatch(
        features=np.vstack([block["features"] for block in blocks]).astype(np.float32),
        labels=np.concatenate([block["labels"] for block in blocks]),
        gene_ids=np.concatenate([block["pairs"][:, 0] for block in blocks]),
        disease_ids=np.concatenate([block["pairs"][:, 1] for block in blocks]),
        pair_ids=pair_ids,
        anchor_ids=np.concatenate([block["anchor_ids"] for block in blocks]),
        sample_types=np.concatenate([block["sample_types"] for block in blocks]),
        repeat_ids=np.concatenate([block["repeat_ids"] for block in blocks]),
        descriptions=descriptions,
    )


def same_disease_bpr_pairs(
    batch: CalibrationBatch, subset: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """在给定子集内按 anchor 配对同疾病未知样本与对应正样本。

    均匀未知不进入返回值。每个返回的下标都相对于完整 batch，且同属 subset。
    """

    subset = np.asarray(subset, dtype=np.int64)
    subset_set = set(subset.tolist())
    positives: dict[int, int] = {}
    negatives: dict[int, list[int]] = {}
    for index in subset.tolist():
        anchor = int(batch.anchor_ids[index])
        sample_type = str(batch.sample_types[index])
        if sample_type == SAMPLE_POSITIVE:
            positives[anchor] = index
        elif sample_type == SAMPLE_SAME_DISEASE:
            negatives.setdefault(anchor, []).append(index)
    pos_indices: list[int] = []
    neg_indices: list[int] = []
    for anchor, pos_index in positives.items():
        if pos_index not in subset_set:
            continue
        for neg_index in negatives.get(anchor, []):
            if neg_index not in subset_set:
                continue
            if int(batch.disease_ids[pos_index]) != int(batch.disease_ids[neg_index]):
                raise ValueError("BPR pair diseases do not match")
            pos_indices.append(pos_index)
            neg_indices.append(neg_index)
    return np.asarray(pos_indices, dtype=np.int64), np.asarray(
        neg_indices, dtype=np.int64
    )


def mean_std_reports(
    reports: list[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """按指标计算多折均值和样本标准差。

    多折时使用 ddof=1；单折筛选没有方差信息，标准差记为 0。
    """

    if not reports:
        return {}
    return {
        key: {
            "mean": float(np.mean([report[key] for report in reports])),
            "std": float(np.std([report[key] for report in reports], ddof=1))
            if len(reports) > 1
            else 0.0,
        }
        for key in reports[0]
    }
