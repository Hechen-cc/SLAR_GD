"""v5 的 24 维候选特征：复用 v4 的 20 列，替换原来的两个超图分数。

不修改 FEATURE_NAMES 或 build_scorer。pair_features 仍只访问候选对，
方向传播因子由 directional_hypergraph 提供。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .directional_hypergraph import (
    DirectionalHypergraphFactors,
    build_directional_hypergraph,
    pair_directional_scores,
)
from .features import BiologicalViews
from .model import MFGHScorer, build_scorer


V5_FEATURE_NAMES = (
    "GO功能传播",
    "PPI网络传播",
    "HPO表型传播",
    "局部图推理",
    "全局图推理",
    "基因侧一层组关系传播",
    "基因侧两层组关系传播",
    "疾病侧一层组关系传播",
    "疾病侧两层组关系传播",
    "1维矩阵补全",
    "2维矩阵补全",
    "4维矩阵补全",
    "8维矩阵补全",
    "16维矩阵补全",
    "32维矩阵补全",
    "64维矩阵补全",
    "128维矩阵补全",
    "256维矩阵补全",
    "基因GO覆盖标记",
    "疾病HPO覆盖标记",
    "基因训练关联数量",
    "疾病训练关联数量",
    "三步关联路径计数",
    "加权三步关联路径",
)

# 最终接口删除两个直接度数特征和普通路径，旧 24 列接口继续服务历史实验。
FINAL_21_COLUMNS = tuple(range(20)) + (23,)
FINAL_21_FEATURE_NAMES = tuple(V5_FEATURE_NAMES[i] for i in FINAL_21_COLUMNS)
FINAL21_GROUP_COLUMNS = {
    "bio": (0, 1, 2, 18, 19),
    "graph": (3, 4),
    "hyper": (5, 6, 7, 8),
    "matrix": tuple(range(9, 18)),
    "path": (20,),
}
FINAL21_ABLATION_GROUPS = {
    "full": tuple(range(21)),
    "no_biological": tuple(i for i in range(21) if i not in FINAL21_GROUP_COLUMNS["bio"]),
    "no_graph_reasoning": tuple(i for i in range(21) if i not in FINAL21_GROUP_COLUMNS["graph"]),
    "no_directional_hypergraph": tuple(i for i in range(21) if i not in FINAL21_GROUP_COLUMNS["hyper"]),
    "no_matrix_completion": tuple(i for i in range(21) if i not in FINAL21_GROUP_COLUMNS["matrix"]),
    "no_path": tuple(i for i in range(21) if i not in FINAL21_GROUP_COLUMNS["path"]),
}
# 矩阵 9 列对应秩 1,2,4,8,16,32,64,128,256；压缩只留概括尺度 16 与完整 256。
COMPACT_MATRIX_COLUMNS = (13, 17)
COMPACT_COLUMNS = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 13, 17, 18, 19, 20,
)
COMPACT_FEATURE_NAMES = tuple(FINAL_21_FEATURE_NAMES[i] for i in COMPACT_COLUMNS)
TOPOLOGY_COLUMNS = (
    *FINAL21_GROUP_COLUMNS["graph"],
    *FINAL21_GROUP_COLUMNS["hyper"],
    *FINAL21_GROUP_COLUMNS["matrix"],
    *FINAL21_GROUP_COLUMNS["path"],
)


def select_final21_features(features: np.ndarray) -> np.ndarray:
    """从明确的 v5 24 列超集取最终 21 列，禁止猜测输入的列语义。"""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != len(V5_FEATURE_NAMES):
        raise ValueError("expected v5 features with shape [N, 24]")
    return features[:, FINAL_21_COLUMNS]

V5_GROUP_COLUMNS = {
    "bio": (0, 1, 2, 18, 19),
    "graph": (3, 4),
    "hyper_gene": (5, 6),
    "hyper_disease": (7, 8),
    "matrix": tuple(range(9, 18)),
    "path": (22, 23),
}
V5_RELIABILITY_COLUMNS = (18, 19, 20, 21)
V5_FEATURE_GROUPS = {
    "full": tuple(range(24)),
    "no_biological": tuple(
        i for i in range(24) if i not in V5_GROUP_COLUMNS["bio"]
    ),
    "no_graph_reasoning": tuple(
        i for i in range(24) if i not in V5_GROUP_COLUMNS["graph"]
    ),
    "no_directional_hypergraph": tuple(
        i for i in range(24) if i not in (5, 6, 7, 8)
    ),
    "no_gene_hypergraph": tuple(
        i for i in range(24) if i not in V5_GROUP_COLUMNS["hyper_gene"]
    ),
    "no_disease_hypergraph": tuple(
        i for i in range(24) if i not in V5_GROUP_COLUMNS["hyper_disease"]
    ),
    "no_matrix_completion": tuple(
        i for i in range(24) if i not in V5_GROUP_COLUMNS["matrix"]
    ),
    "no_paths": tuple(i for i in range(24) if i not in V5_GROUP_COLUMNS["path"]),
    "directional_hypergraph_only": (5, 6, 7, 8),
}


@dataclass
class V5Scorer:
    """在 v4 打分器外包一层 24 维特征接口，供校准与排序复用。"""

    base: MFGHScorer
    directional: DirectionalHypergraphFactors

    @property
    def matrix_gene(self) -> np.ndarray:
        """转发给高分未知采样，不改变 v4 补全因子。"""

        return self.base.matrix_gene

    @property
    def matrix_disease(self) -> np.ndarray:
        """转发给高分未知采样。"""

        return self.base.matrix_disease

    def pair_features(self, pairs: np.ndarray) -> np.ndarray:
        """返回 N×24 特征：前 5 列与后 17 列来自 v4，中间 4 列为方向传播。"""

        legacy = self.base.pair_features(pairs)
        directional = pair_directional_scores(self.directional, pairs)
        return np.column_stack((legacy[:, :5], directional, legacy[:, 7:])).astype(
            np.float32
        )


def build_v5_scorer(
    association_train: sparse.spmatrix,
    views: BiologicalViews,
    *,
    matrix_rank: int = 256,
    hypergraph_rank: int = 128,
    seed: int = 20260826,
) -> V5Scorer:
    """先构建未改动的 v4 打分器，再附加方向独立超图因子。"""

    base = build_scorer(
        association_train,
        views,
        matrix_rank=matrix_rank,
        hypergraph_rank=hypergraph_rank,
        seed=seed,
    )
    directional = build_directional_hypergraph(
        association_train, rank=hypergraph_rank, seed=seed
    )
    return V5Scorer(base=base, directional=directional)


@dataclass
class Final21Scorer:
    """校准和全候选预测共用的最终列接口。"""

    base: V5Scorer

    @property
    def matrix_gene(self) -> np.ndarray:
        return self.base.matrix_gene

    @property
    def matrix_disease(self) -> np.ndarray:
        return self.base.matrix_disease

    def pair_features(self, pairs: np.ndarray) -> np.ndarray:
        return select_final21_features(self.base.pair_features(pairs))

    def clear_path_cache(self) -> None:
        """完成一批疾病后释放路径缓存，限制全候选推理的常驻内存。"""
        self.base.base.path_cache.clear()


def build_final21_scorer(
    association_train: sparse.spmatrix,
    views: BiologicalViews,
    *,
    matrix_rank: int = 256,
    hypergraph_rank: int = 128,
    seed: int = 20260826,
) -> Final21Scorer:
    return Final21Scorer(build_v5_scorer(
        association_train, views, matrix_rank=matrix_rank,
        hypergraph_rank=hypergraph_rank, seed=seed,
    ))
