"""方向独立的双向组关系传播，只用稀疏乘法与低秩因子。

第一次归一化得到 B 后，不再显式构造 P_G、P_D 或完整 G×D 分数矩阵。
基因侧 Q_G B、Q_G^2 B 与疾病侧 B Q_D、B Q_D^2 分别用左右因子按候选对取分。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


EPS = 1.0e-12


@dataclass(frozen=True)
class DirectionalHypergraphFactors:
    """一折训练关联对应的方向传播低秩因子。

    任意完整 G×D 分数都写成 left[gene] 与 right[disease] 的逐维乘积累加，
    因此打分时只访问候选行，不会物化 8947×13074 稠密矩阵。
    """

    gene_one_left: np.ndarray
    gene_one_right: np.ndarray
    gene_two_left: np.ndarray
    gene_two_right: np.ndarray
    disease_one_left: np.ndarray
    disease_one_right: np.ndarray
    disease_two_left: np.ndarray
    disease_two_right: np.ndarray
    hyper_raw_values: np.ndarray
    pg_degree: np.ndarray
    pd_degree: np.ndarray


def normalized_incidence(association: sparse.spmatrix) -> sparse.csr_matrix:
    """对训练关联矩阵做两侧对称归一化并返回矩阵 ``B``。

    计算公式为 ``B = D_G^{-1/2} A D_D^{-1/2}``。两侧归一化用于同时
    抑制高关联基因和高关联疾病的数量优势；没有训练关联的节点缩放为 0，
    避免除零和无穷值进入后续传播。
    """

    association = association.tocsr().astype(np.float32)
    row_sum = np.asarray(association.sum(axis=1)).ravel()
    col_sum = np.asarray(association.sum(axis=0)).ravel()
    row_scale = np.zeros_like(row_sum, dtype=np.float32)
    col_scale = np.zeros_like(col_sum, dtype=np.float32)
    row_scale[row_sum > 0] = np.power(row_sum[row_sum > 0], -0.5)
    col_scale[col_sum > 0] = np.power(col_sum[col_sum > 0], -0.5)
    return (sparse.diags(row_scale) @ association @ sparse.diags(col_scale)).tocsr()


def projection_degrees(normalized: sparse.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """分别计算基因投影图和疾病投影图的节点度。

    ``P_G = BB^T`` 和 ``P_D = B^TB`` 都是大方阵。这里利用
    ``B(B^T 1)`` 和 ``B^T(B 1)`` 直接得到二者的行和，避免显式构造方阵。
    """

    normalized = normalized.tocsr().astype(np.float32)
    ones_gene = np.ones(normalized.shape[0], dtype=np.float32)
    ones_disease = np.ones(normalized.shape[1], dtype=np.float32)
    pg_degree = np.asarray(normalized @ (normalized.T @ ones_gene), dtype=np.float32).ravel()
    pd_degree = np.asarray(normalized.T @ (normalized @ ones_disease), dtype=np.float32).ravel()
    return pg_degree, pd_degree


def degree_scale(degree: np.ndarray) -> np.ndarray:
    """把正度数转为 -1/2 次幂，零度和近零保持 0。"""

    degree = np.asarray(degree, dtype=np.float32).ravel()
    scale = np.zeros_like(degree, dtype=np.float32)
    usable = degree > EPS
    scale[usable] = np.power(degree[usable], -0.5)
    return scale


def _factor_product(left_factor: np.ndarray, right_factor: np.ndarray) -> np.ndarray:
    """计算 X (X^T Y)，X 为 n×r，Y 为 n×r，结果仍是 n×r。"""

    return left_factor @ (left_factor.T @ right_factor)


def build_directional_factors_from_svd(
    gene_u: np.ndarray,
    raw_values: np.ndarray,
    disease_v: np.ndarray,
    pg_degree: np.ndarray,
    pd_degree: np.ndarray,
) -> DirectionalHypergraphFactors:
    """由 ``B≈UΣV^T`` 构造四组方向独立传播的低秩因子。

    基因侧和疾病侧分别使用自己的投影图度数进行第二次归一化，因此最终的
    一层、两层传播不再是同一矩阵乘法的两种写法。返回左右因子而非完整分数
    矩阵，使调用方可以只为实际候选对计算点积分数。
    """

    values = np.maximum(np.asarray(raw_values, dtype=np.float32).ravel(), 0.0)
    gene_u = np.asarray(gene_u, dtype=np.float32)
    disease_v = np.asarray(disease_v, dtype=np.float32)
    pg_scale = degree_scale(pg_degree)
    pd_scale = degree_scale(pd_degree)
    sqrt_values = np.sqrt(values)
    base_gene = gene_u * sqrt_values[None, :]
    base_disease = disease_v * sqrt_values[None, :]
    qg_factor = (pg_scale[:, None] * gene_u) * values[None, :]
    qd_factor = (pd_scale[:, None] * disease_v) * values[None, :]
    gene_one_left = _factor_product(qg_factor, base_gene)
    gene_two_left = _factor_product(qg_factor, gene_one_left)
    disease_one_right = _factor_product(qd_factor, base_disease)
    disease_two_right = _factor_product(qd_factor, disease_one_right)
    return DirectionalHypergraphFactors(
        gene_one_left=gene_one_left.astype(np.float32),
        gene_one_right=base_disease.astype(np.float32),
        gene_two_left=gene_two_left.astype(np.float32),
        gene_two_right=base_disease.astype(np.float32),
        disease_one_left=base_gene.astype(np.float32),
        disease_one_right=disease_one_right.astype(np.float32),
        disease_two_left=base_gene.astype(np.float32),
        disease_two_right=disease_two_right.astype(np.float32),
        hyper_raw_values=values.astype(np.float32),
        pg_degree=np.asarray(pg_degree, dtype=np.float32).ravel(),
        pd_degree=np.asarray(pd_degree, dtype=np.float32).ravel(),
    )


def build_directional_hypergraph(
    association_train: sparse.spmatrix,
    *,
    rank: int = 128,
    seed: int = 20260826,
) -> DirectionalHypergraphFactors:
    """从当前折训练关联完整构建方向独立传播模块。

    该函数依次完成第一次关联矩阵归一化、两个投影方向的度数计算、随机截断
    SVD，以及四组低秩传播因子的构建。输入中不得包含校准边或测试边。
    """

    normalized = normalized_incidence(association_train)
    pg_degree, pd_degree = projection_degrees(normalized)
    usable = min(rank, max(1, min(normalized.shape) - 1))
    gene_u, raw_values, disease_t = randomized_svd(
        normalized,
        n_components=usable,
        n_iter=5,
        random_state=seed + 1,
    )
    return build_directional_factors_from_svd(
        gene_u, raw_values, disease_t.T, pg_degree, pd_degree
    )


def pair_directional_scores(
    factors: DirectionalHypergraphFactors, pairs: np.ndarray
) -> np.ndarray:
    """按候选对返回四个方向传播特征。

    输出列顺序固定为基因侧一层、基因侧两层、疾病侧一层、疾病侧两层；
    每行与输入 ``pairs`` 中同一位置的 ``[gene, disease]`` 一一对应。
    """

    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must have shape [N, 2]")
    gene, disease = pairs[:, 0], pairs[:, 1]
    gene_one = np.sum(
        factors.gene_one_left[gene] * factors.gene_one_right[disease], axis=1
    )
    gene_two = np.sum(
        factors.gene_two_left[gene] * factors.gene_two_right[disease], axis=1
    )
    disease_one = np.sum(
        factors.disease_one_left[gene] * factors.disease_one_right[disease], axis=1
    )
    disease_two = np.sum(
        factors.disease_two_left[gene] * factors.disease_two_right[disease], axis=1
    )
    return np.column_stack((gene_one, gene_two, disease_one, disease_two)).astype(
        np.float32
    )
