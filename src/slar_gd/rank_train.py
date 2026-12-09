"""QREC-GDA 所需的排序评估兼容层。

原始 MFGH-GDA 的 ``rank_train`` 模块还包含神经网络训练代码。QREC-GDA
只调用同疾病候选集合上的 AUPR，因此独立项目保留这个轻量实现，避免引入
PyTorch、TabM 等与当前模型无关的依赖。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from .experiments import CalibrationBatch, SAMPLE_POSITIVE, SAMPLE_SAME_DISEASE


def same_disease_aupr(
    scores: np.ndarray, batch: CalibrationBatch, indices: np.ndarray
) -> float:
    """计算正例与同疾病困难负例构成的候选集合上的 AUPR。"""

    indices = np.asarray(indices, dtype=np.int64)
    keep = np.isin(
        batch.sample_types[indices], (SAMPLE_POSITIVE, SAMPLE_SAME_DISEASE)
    )
    chosen = indices[keep]
    if len(chosen) == 0 or len(np.unique(batch.labels[chosen])) < 2:
        return 0.0
    return float(
        average_precision_score(batch.labels[chosen], np.asarray(scores)[chosen])
    )
