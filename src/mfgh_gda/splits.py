"""正关联十折划分、未知样本抽取和原始 HerGePred 协议读取。

本模块中的“unknown”指数据库中没有已知关联的组合，并不代表经过生物学
验证的真阴性。所有采样函数都会避开完整已知关联矩阵。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.model_selection import KFold, train_test_split

from .data import HeterogeneousData


@dataclass(frozen=True)
class EdgeFold:
    """一折边级实验的训练、校准、测试正样本和均匀未知样本。"""

    train_positive: np.ndarray
    validation_positive: np.ndarray
    test_positive: np.ndarray
    test_negative: np.ndarray


def positive_pairs(association: sparse.csr_matrix) -> np.ndarray:
    """把关联矩阵非零位置导出为 [gene, disease] 整数对。"""

    gene, disease = association.nonzero()
    return np.column_stack((gene, disease)).astype(np.int64)


def pairs_to_matrix(
    pairs: np.ndarray, shape: tuple[int, int]
) -> sparse.csr_matrix:
    """把 [gene, disease] 整数对还原为二值 CSR 关联矩阵。"""

    pairs = np.asarray(pairs, dtype=np.int64)
    values = np.ones(len(pairs), dtype=np.float32)
    return sparse.csr_matrix(
        (values, (pairs[:, 0], pairs[:, 1])), shape=shape, dtype=np.float32
    )


def pair_linear_ids(pairs: np.ndarray, n_diseases: int) -> np.ndarray:
    """把 [gene, disease] 对编码为互不冲突的线性编号。"""

    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.size == 0:
        return np.zeros(0, dtype=np.int64)
    return pairs[:, 0] * np.int64(n_diseases) + pairs[:, 1]


def sample_unknown_pairs(
    association: sparse.csr_matrix,
    count: int,
    *,
    seed: int,
    excluded: set[int] | None = None,
) -> np.ndarray:
    """从完整基因×疾病空间均匀抽取互不重复的未标注组合。

    association 应传入完整已知矩阵，而不是折内训练矩阵；这样校准边和测试
    正边不会被错误采成未知样本。excluded 可额外屏蔽调用方已占用的位置。
    """

    rng = np.random.default_rng(seed)
    n_genes, n_diseases = association.shape
    positive_linear = set(
        (association.nonzero()[0] * n_diseases + association.nonzero()[1]).tolist()
    )
    forbidden = positive_linear | (excluded or set())
    chosen: set[int] = set()
    # 数据极稀疏，批量提议再用集合拒绝已知边比逐个生成更高效。
    while len(chosen) < count:
        batch = max(4096, 2 * (count - len(chosen)))
        gene = rng.integers(0, n_genes, size=batch, dtype=np.int64)
        disease = rng.integers(0, n_diseases, size=batch, dtype=np.int64)
        for linear in (gene * n_diseases + disease).tolist():
            if linear not in forbidden and linear not in chosen:
                chosen.add(linear)
                if len(chosen) == count:
                    break
    linear = np.fromiter(sorted(chosen), dtype=np.int64)
    return np.column_stack((linear // n_diseases, linear % n_diseases))


def sample_same_disease_unknown_pairs(
    association: sparse.csr_matrix,
    positive_pairs_to_match: np.ndarray,
    *,
    seed: int,
    excluded: set[int] | None = None,
) -> np.ndarray:
    """为每个正关联抽取同一疾病下的一个未标注基因。

    输出疾病列与输入逐行一致，且单次调用内不重复。excluded 用于屏蔽此前
    已经占用的未知对，避免多组同疾病样本或均匀未知之间出现相同组合。
    """
    rng = np.random.default_rng(seed)
    n_genes, n_diseases = association.shape
    full_gene, full_disease = association.nonzero()
    forbidden = set((full_gene * n_diseases + full_disease).tolist())
    if excluded:
        forbidden |= excluded
    selected: list[tuple[int, int]] = []
    selected_linear: set[int] = set()
    for _, disease in np.asarray(positive_pairs_to_match, dtype=np.int64):
        candidate: int | None = None
        for gene in rng.permutation(n_genes):
            linear = int(gene) * n_diseases + int(disease)
            if linear not in forbidden and linear not in selected_linear:
                candidate = int(gene)
                selected_linear.add(linear)
                break
        if candidate is None:
            pool = np.arange(n_genes, dtype=np.int64)
            rng.shuffle(pool)
            for gene in pool:
                linear = int(gene) * n_diseases + int(disease)
                if linear not in forbidden and linear not in selected_linear:
                    candidate = int(gene)
                    selected_linear.add(linear)
                    break
        if candidate is None:
            raise ValueError(
                f"disease {int(disease)} has no remaining unused unknown genes"
            )
        selected.append((candidate, int(disease)))
    return np.asarray(selected, dtype=np.int64)


def sample_high_score_same_disease_unknown_pairs(
    association: sparse.csr_matrix,
    positive_pairs_to_match: np.ndarray,
    gene_factors: np.ndarray,
    disease_factors: np.ndarray,
    *,
    factor_count: int = 32,
    block_index: int = 0,
    excluded: set[int] | None = None,
) -> np.ndarray:
    """按低秩补全分数选择每个疾病的高分未标注基因。

    block_index 可依次取不重叠的高分候选块。这是困难样本筛选实验接口，
    正式 v3 因实测性能下降而没有启用。
    """
    positive_pairs_to_match = np.asarray(positive_pairs_to_match, dtype=np.int64)
    gene_factors = np.asarray(gene_factors, dtype=np.float32)
    disease_factors = np.asarray(disease_factors, dtype=np.float32)
    if positive_pairs_to_match.ndim != 2 or positive_pairs_to_match.shape[1] != 2:
        raise ValueError("positive_pairs_to_match must have shape [N, 2]")
    if gene_factors.shape[0] != association.shape[0]:
        raise ValueError("gene factor count does not match association matrix")
    if disease_factors.shape[0] != association.shape[1]:
        raise ValueError("disease factor count does not match association matrix")
    if block_index < 0:
        raise ValueError("block_index must be non-negative")

    usable = min(factor_count, gene_factors.shape[1], disease_factors.shape[1])
    association_csc = association.tocsc()
    n_diseases = association.shape[1]
    output = np.empty_like(positive_pairs_to_match)
    disease_to_positions: dict[int, list[int]] = {}
    for position, disease in enumerate(positive_pairs_to_match[:, 1]):
        disease_to_positions.setdefault(int(disease), []).append(position)

    # 同一疾病一次完成全基因打分，避免对重复查询反复做矩阵乘法。
    for disease, positions in disease_to_positions.items():
        scores = gene_factors[:, :usable] @ disease_factors[disease, :usable]
        known_start = association_csc.indptr[disease]
        known_end = association_csc.indptr[disease + 1]
        known_genes = association_csc.indices[known_start:known_end]
        scores = np.asarray(scores, dtype=np.float64)
        scores[known_genes] = -np.inf
        if excluded:
            for gene in range(association.shape[0]):
                if int(gene) * n_diseases + disease in excluded:
                    scores[gene] = -np.inf
        block_size = len(positions)
        stop = (block_index + 1) * block_size
        available = int(np.isfinite(scores).sum())
        if stop > available:
            raise ValueError(
                f"disease {disease} has only {available} usable unknown genes"
            )
        selected_pool = np.argpartition(scores, -stop)[-stop:]
        selected_pool = selected_pool[
            np.argsort(-scores[selected_pool], kind="stable")
        ]
        selected = selected_pool[
            block_index * block_size : (block_index + 1) * block_size
        ]
        for position, gene in zip(positions, selected):
            output[position] = (int(gene), disease)
    return output


def balanced_edge_folds(
    association: sparse.csr_matrix,
    *,
    n_splits: int = 10,
    validation_ratio: float = 0.1,
    seed: int = 20260821,
) -> list[EdgeFold]:
    """构建可复现的正关联边级 K 折与折内校准集。

    外层测试正边在各折之间互斥并覆盖全部正关联。外层训练边再按
    validation_ratio 切出校准正边；每个测试正边配一个全局均匀未知组合。
    """

    positives = positive_pairs(association)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[EdgeFold] = []
    for fold_index, (train_index, test_index) in enumerate(splitter.split(positives)):
        outer_train = positives[train_index]
        train_pos, validation_pos = train_test_split(
            outer_train,
            test_size=validation_ratio,
            random_state=seed + fold_index,
            shuffle=True,
        )
        test_pos = positives[test_index]
        test_neg = sample_unknown_pairs(
            association, len(test_pos), seed=seed + 10_000 + fold_index
        )
        folds.append(
            EdgeFold(
                train_positive=np.asarray(train_pos, dtype=np.int64),
                validation_positive=np.asarray(validation_pos, dtype=np.int64),
                test_positive=np.asarray(test_pos, dtype=np.int64),
                test_negative=test_neg,
            )
        )
    return folds


def load_hergepred_folds(
    path: str | Path, data: HeterogeneousData
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """读取原始 HerGePred 十折并转换为项目连续整数下标。

    每折依次返回训练边、有效测试边和原协议无效边。JSON 中的关系顺序为
    [疾病, 基因]，返回数组统一改为 [基因, 疾病]。
    """

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    gene_index = {name: i for i, name in enumerate(data.genes)}
    disease_index = {name: i for i, name in enumerate(data.diseases)}

    def convert(pairs: list[list[str]]) -> np.ndarray:
        """过滤基准外节点并把名称对转换为整数对。"""

        converted = [
            (gene_index[gene], disease_index[disease])
            for disease, gene in pairs
            if gene in gene_index and disease in disease_index
        ]
        return np.asarray(converted, dtype=np.int64).reshape(-1, 2)

    return [
        (convert(raw[str(i)]["d_train"]), convert(raw[str(i)]["e_test"]), convert(raw[str(i)]["f_invalid"]))
        for i in range(10)
    ]
