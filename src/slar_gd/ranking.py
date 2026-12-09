"""按疾病查询和全候选合并两种层次计算排序指标。"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def disease_ranking_metrics(
    scores: np.ndarray,
    candidate_genes: np.ndarray,
    relevant_genes: set[int],
    *,
    ks: tuple[int, ...] = (1, 3, 10, 20, 50),
) -> dict[str, float]:
    """评价一个疾病查询下的候选基因排序。

    AP 和 MRR 聚焦相关基因出现的位置；AP@K 是把同一 AP 累计式截断
    到前 K 位，并继续除以该疾病的全部相关基因数。APmin@K 同时记录
    使用 min(相关基因数, K) 作分母的推荐系统口径，避免以后因口径不同
    重跑正式实验。P/R/F1/HR@K 描述固定推荐长度下的命中质量。稳定排序
    确保相同分数时结果可复现。
    """

    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    ranked = np.asarray(candidate_genes, dtype=np.int64)[order]
    relevance = np.fromiter(
        (int(gene) in relevant_genes for gene in ranked),
        dtype=bool,
        count=len(ranked),
    )
    hit_positions = np.flatnonzero(relevance)
    report: dict[str, float] = {
        "AP": 0.0,
        "MRR": float(1.0 / (hit_positions[0] + 1)) if hit_positions.size else 0.0,
    }
    if hit_positions.size:
        # 只在相关基因位置累计 precision，得到该疾病的 average precision。
        precisions = np.arange(1, hit_positions.size + 1) / (hit_positions + 1)
        report["AP"] = float(precisions.sum() / max(len(relevant_genes), 1))
    for k in ks:
        cutoff = min(k, len(ranked))
        cutoff_relevance = relevance[:cutoff]
        hits = int(cutoff_relevance.sum())
        if hits:
            precision_by_rank = np.cumsum(cutoff_relevance) / np.arange(
                1, cutoff + 1
            )
            precision_sum = float(precision_by_rank[cutoff_relevance].sum())
            report[f"AP@{k}"] = precision_sum / max(len(relevant_genes), 1)
            report[f"APmin@{k}"] = precision_sum / max(
                min(len(relevant_genes), k), 1
            )
        else:
            report[f"AP@{k}"] = 0.0
            report[f"APmin@{k}"] = 0.0
        precision = hits / max(cutoff, 1)
        recall = hits / max(len(relevant_genes), 1)
        report[f"P@{k}"] = float(precision)
        report[f"R@{k}"] = float(recall)
        report[f"F1@{k}"] = float(
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        report[f"HR@{k}"] = float(hits > 0)
    return report


def aggregate_disease_rankings(
    reports: list[dict[str, float]],
) -> dict[str, float]:
    """对疾病级报告做宏平均，使每个疾病拥有相同权重。"""

    if not reports:
        return {}
    return {
        key: float(np.mean([report[key] for report in reports]))
        for key in reports[0]
    }


def global_candidate_metrics(
    labels: np.ndarray, scores: np.ndarray
) -> dict[str, float]:
    """合并全部疾病候选并计算全局 AUC、AP 和正例比例。"""

    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    return {
        "AUC": float(roc_auc_score(labels, scores)),
        "AUPR": float(average_precision_score(labels, scores)),
        "positive_prevalence": float(labels.mean()),
    }
