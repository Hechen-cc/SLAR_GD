"""构建折内 MFGH-GDA 打分器并为候选对生成 22 维特征。

所有依赖基因—疾病关联的运算只接收 association_train，调用方必须先移除
校准边或测试边。固定 GO/PPI/HPO 图由 features.py 提供；本模块负责直接
传播、局部/全局图推理、双向超图、多秩矩阵补全、节点度和三步路径。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

from .features import BiologicalViews


# 特征顺序是模型与结果文件之间的稳定契约。新增或重排特征时，必须同步
# FEATURE_GROUPS、实验结果版本和相关文档。
FEATURE_NAMES = (
    "GO功能传播",
    "PPI网络传播",
    "HPO表型传播",
    "局部图推理",
    "全局图推理",
    "双向超图一层传播",
    "双向超图两层传播",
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

# 消融与筛选实验通过列下标复用同一批候选特征，避免不同变体重新抽样。
FEATURE_GROUPS = {
    "full": tuple(range(len(FEATURE_NAMES))),
    "v2_features": (0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17),
    "v2_plus_counts": (0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
    "v2_plus_rank4": (0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17),
    "v2_plus_rank2_4": (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17),
    "v2_plus_rank1_2_4": tuple(range(18)),
    "v3_base": tuple(range(20)),
    "v3_plus_paths": tuple(range(22)),
    "no_8_16_ranks": (0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16, 17),
    "no_functional_views": tuple(range(3, len(FEATURE_NAMES))),
    "no_graph_reasoning": (0, 1, 2, 5, 6, *range(7, len(FEATURE_NAMES))),
    "no_dual_hypergraph": (0, 1, 2, 3, 4, *range(7, len(FEATURE_NAMES))),
    "no_matrix_completion": (0, 1, 2, 3, 4, 5, 6, 16, 17, 18, 19, 20, 21),
    "graph_only": (0, 1, 2, 3, 4, 16, 17, 18, 19),
    "hypergraph_only": (5, 6),
    "matrix_only": tuple(range(7, 16)),
    "no_paths": tuple(i for i in range(len(FEATURE_NAMES)) if i not in (20, 21)),
    "weighted_path_only": tuple(i for i in range(len(FEATURE_NAMES)) if i != 20),
    "raw_path_only": tuple(i for i in range(len(FEATURE_NAMES)) if i != 21),
    "no_association_counts": tuple(
        i for i in range(len(FEATURE_NAMES)) if i not in (18, 19)
    ),
    "no_gene_association_count": tuple(
        i for i in range(len(FEATURE_NAMES)) if i != 18
    ),
    "no_disease_association_count": tuple(
        i for i in range(len(FEATURE_NAMES)) if i != 19
    ),
}


@dataclass(frozen=True)
class MFGHScorer:
    """一折训练关联对应的可复用候选特征生成器。

    稀疏 score 矩阵保存图传播结果；matrix_* 和 hyper_* 保存低秩因子，
    只在请求候选对时计算点积；association_train 同时支持按疾病分块计算
    三步路径。path_cache 是性能缓存，不改变数学结果。
    """

    go_score: sparse.csr_matrix
    ppi_score: sparse.csr_matrix
    hpo_score: sparse.csr_matrix
    graph_local_score: sparse.csr_matrix
    graph_global_score: sparse.csr_matrix
    matrix_gene: np.ndarray
    matrix_disease: np.ndarray
    hyper_gene: np.ndarray
    hyper_disease: np.ndarray
    hyper_values: np.ndarray
    gene_go_covered: np.ndarray
    disease_hpo_covered: np.ndarray
    gene_association_count: np.ndarray
    disease_association_count: np.ndarray
    association_train: sparse.csr_matrix
    association_train_csc: sparse.csc_matrix
    inverse_gene_count: np.ndarray
    inverse_disease_count: np.ndarray
    path_cache: dict[int, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, compare=False
    )

    def _path_scores(self, gene: np.ndarray, disease: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """计算候选对的原始与度加权三步关联路径分数。

        原始分数等价于 A A^T A 在候选位置的值，对应
        基因→已有疾病→已有基因→目标疾病。加权版本降低高度中间基因和
        疾病的贡献。按 128 个疾病分块可避免构造完整的 G×D 稠密矩阵。
        """

        raw_result = np.empty(len(gene), dtype=np.float32)
        weighted_result = np.empty(len(gene), dtype=np.float32)
        missing = [
            int(index)
            for index in np.unique(disease)
            if int(index) not in self.path_cache
        ]
        for start in range(0, len(missing), 128):
            disease_block = missing[start : start + 128]
            # A[:, d] 给出每个目标疾病在训练折中的已知基因集合。
            target_genes = self.association_train_csc[:, disease_block].tocsr()
            # A^T A[:, d] 统计其他疾病与目标疾病共享了多少训练基因。
            shared_diseases = self.association_train.T @ target_genes
            # 左乘 A 得到每个候选基因通向目标疾病的三步路径数量。
            raw_block = np.asarray(
                (self.association_train @ shared_diseases).toarray(),
                dtype=np.float32,
            )
            # 先按基因度、再按疾病度降权，减少热门中间节点主导分数。
            weighted_target = target_genes.multiply(
                self.inverse_gene_count[:, None]
            )
            weighted_shared = (
                self.association_train.T @ weighted_target
            ).multiply(self.inverse_disease_count[:, None])
            weighted_block = np.asarray(
                (self.association_train @ weighted_shared).toarray(),
                dtype=np.float32,
            )
            # 缓存整列，使同一疾病的后续候选查询无需重复稀疏乘法。
            for column, disease_value in enumerate(disease_block):
                self.path_cache[disease_value] = (
                    raw_block[:, column].copy(),
                    weighted_block[:, column].copy(),
                )
        for disease_index in np.unique(disease):
            disease_value = int(disease_index)
            cached = self.path_cache[disease_value]
            selected = disease == disease_index
            raw_result[selected] = cached[0][gene[selected]]
            weighted_result[selected] = cached[1][gene[selected]]
        return raw_result, weighted_result

    def pair_features(self, pairs: np.ndarray) -> np.ndarray:
        """按 FEATURE_NAMES 顺序返回 N×22 的候选特征矩阵。

        Args:
            pairs: 形状为 [N, 2] 的整数数组，每行是 [gene, disease]。

        Raises:
            ValueError: 输入不是两列候选对。
        """

        pairs = np.asarray(pairs, dtype=np.int64)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("pairs must have shape [N, 2]")
        gene, disease = pairs[:, 0], pairs[:, 1]
        go_score = np.asarray(self.go_score[gene, disease]).ravel()
        ppi_score = np.asarray(self.ppi_score[gene, disease]).ravel()
        hpo_score = np.asarray(self.hpo_score[gene, disease]).ravel()
        local_score = np.asarray(self.graph_local_score[gene, disease]).ravel()
        global_score = np.asarray(self.graph_global_score[gene, disease]).ravel()

        # U*sqrt(S) 与 V*sqrt(S) 的逐维乘积累加可重建 U S V^T。181–187行是九种矩阵补全分数
        matrix_product = self.matrix_gene[gene] * self.matrix_disease[disease]
        # 同一次 256 维分解按前缀截取九种秩，避免重复运行九次 SVD。
        matrix_scores = [
            np.sum(matrix_product[:, : min(cut, matrix_product.shape[1])], axis=1)
            for cut in (1, 2, 4, 8, 16, 32, 64, 128, matrix_product.shape[1])
        ]

        # 对归一化关联 H=U S V^T，S^3 与 S^5 分别表示一次、两次
        # 组关系往返传播，得到双向超图的两个尺度。
        hyper_product = self.hyper_gene[gene] * self.hyper_disease[disease]
        one_layer = np.sum(
            hyper_product * self.hyper_values[None, :] ** 3, axis=1
        )
        two_layer = np.sum(
            hyper_product * self.hyper_values[None, :] ** 5, axis=1
        )
        raw_path, weighted_path = self._path_scores(gene, disease)
        # column_stack 的顺序必须与 FEATURE_NAMES 完全一致。
        return np.column_stack(
            (
                go_score,
                ppi_score,
                hpo_score,
                local_score,
                global_score,
                one_layer,
                two_layer,
                *matrix_scores,
                self.gene_go_covered[gene],
                self.disease_hpo_covered[disease],
                self.gene_association_count[gene],
                self.disease_association_count[disease],
                raw_path,
                weighted_path,
            )
        ).astype(np.float32)


def build_scorer(
    association_train: sparse.csr_matrix,
    views: BiologicalViews,
    *,
    matrix_rank: int = 256,
    hypergraph_rank: int = 128,
    seed: int = 20260826,
) -> MFGHScorer:
    """仅用当前训练关联构建一折候选特征生成器。

    Args:
        association_train: 已移除校准/测试边的基因×疾病 CSR 矩阵。
        views: 不依赖基因—疾病标签的固定生物图。
        matrix_rank: 多尺度矩阵补全的最大分解秩。
        hypergraph_rank: 双向超图分解保留秩。
        seed: 两次随机 SVD 的可复现种子。

    Returns:
        可反复为任意候选对生成相同折内特征的 MFGHScorer。
    """

    association_train = association_train.tocsr().astype(np.float32)

    # 三个直接传播分支分别保留 GO、PPI、HPO 的独立生物证据。
    go_score = (views.go_graph @ association_train).tocsr()
    ppi_score = (views.ppi_graph @ association_train).tocsr()
    hpo_score = (association_train @ views.hpo_graph).tocsr()
    # 局部分支平均基因侧一步传播与疾病侧一步传播。
    graph_local_score = (
        0.5
        * (
            views.gene_fused_graph @ association_train
            + association_train @ views.disease_fused_graph
        )
    ).tocsr()
    # 全局分支要求候选两侧的相似邻居之间存在训练关联。
    graph_global_score = (
        views.gene_fused_graph
        @ association_train
        @ views.disease_fused_graph
    ).tocsr()

    # 分解秩不能达到矩阵最短边；正式数据上 usable_matrix_rank 为 256。
    usable_matrix_rank = min(matrix_rank, min(association_train.shape) - 1)
    left, values, right_t = randomized_svd(
        association_train,
        n_components=usable_matrix_rank,
        n_iter=5,
        random_state=seed,
    )
    # 把奇异值平方根平均分配到基因、疾病因子，候选点积即可重建分数。
    root = np.sqrt(np.maximum(values, 0.0)).astype(np.float32)
    matrix_gene = (left.astype(np.float32) * root[None, :]).astype(np.float32)
    matrix_disease = (right_t.T.astype(np.float32) * root[None, :]).astype(
        np.float32
    )

    # 双向超图先按两侧节点度做对称归一化，抑制热门节点的规模优势。
    row_sum = np.asarray(association_train.sum(axis=1)).ravel()
    col_sum = np.asarray(association_train.sum(axis=0)).ravel()
    row_scale = np.zeros_like(row_sum, dtype=np.float32)
    col_scale = np.zeros_like(col_sum, dtype=np.float32)
    row_scale[row_sum > 0] = np.power(row_sum[row_sum > 0], -0.5)
    col_scale[col_sum > 0] = np.power(col_sum[col_sum > 0], -0.5)
    normalized_association = (
        sparse.diags(row_scale)
        @ association_train
        @ sparse.diags(col_scale)
    ).tocsr()
    usable_hyper_rank = min(hypergraph_rank, usable_matrix_rank)
    hyper_gene, hyper_values, hyper_disease_t = randomized_svd(
        normalized_association,
        n_components=usable_hyper_rank,
        n_iter=5,
        random_state=seed + 1,
    )
    # 以最大奇异值归一化，使三次方、五次方传播保持稳定数值范围。
    if hyper_values.size and hyper_values[0] > 0:
        hyper_values = hyper_values / hyper_values[0]

    # 三步路径加权使用真实倒数度；零度节点保持 0，避免除零。
    inverse_gene_count = np.zeros_like(row_sum, dtype=np.float32)
    inverse_disease_count = np.zeros_like(col_sum, dtype=np.float32)
    inverse_gene_count[row_sum > 0] = 1.0 / row_sum[row_sum > 0]
    inverse_disease_count[col_sum > 0] = 1.0 / col_sum[col_sum > 0]

    return MFGHScorer(
        go_score=go_score,
        ppi_score=ppi_score,
        hpo_score=hpo_score,
        graph_local_score=graph_local_score,
        graph_global_score=graph_global_score,
        matrix_gene=matrix_gene,
        matrix_disease=matrix_disease,
        hyper_gene=hyper_gene.astype(np.float32),
        hyper_disease=hyper_disease_t.T.astype(np.float32),
        hyper_values=hyper_values.astype(np.float32),
        # 嵌入零向量表示没有对应 GO/HPO 注释，单独暴露覆盖标记供分类器判断。
        gene_go_covered=(
            np.linalg.norm(views.gene_go_embedding, axis=1) > 0
        ).astype(np.float32),
        disease_hpo_covered=(
            np.linalg.norm(views.disease_hpo_embedding, axis=1) > 0
        ).astype(np.float32),
        # 对数压缩后按当前折最大值缩放，减少极热门节点的长尾影响。
        gene_association_count=(
            np.log1p(row_sum) / max(float(np.log1p(row_sum).max()), 1.0)
        ).astype(np.float32),
        disease_association_count=(
            np.log1p(col_sum) / max(float(np.log1p(col_sum).max()), 1.0)
        ).astype(np.float32),
        association_train=association_train,
        association_train_csc=association_train.tocsc(),
        inverse_gene_count=inverse_gene_count,
        inverse_disease_count=inverse_disease_count,
    )
