"""从 GO、PPI、HPO 构建与标签无关的固定生物视图。

这里的嵌入和图在所有外层折之间复用，因为它们只依赖辅助生物注释，不
读取基因—疾病测试边。所有依赖关联矩阵的候选特征都在 model.py 中按折
重建，以维持标签隔离。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from .data import HeterogeneousData


@dataclass(frozen=True)
class BiologicalViews:
    """固定的基因功能图和疾病表型图。

    两个 embedding 用于判断节点是否有注释；五个稀疏图用于折内传播。
    metadata 记录全部构图参数和源数据哈希，作为缓存有效性的契约。
    """

    gene_go_embedding: np.ndarray
    disease_hpo_embedding: np.ndarray
    go_graph: sparse.csr_matrix
    hpo_graph: sparse.csr_matrix
    ppi_graph: sparse.csr_matrix
    gene_fused_graph: sparse.csr_matrix
    disease_fused_graph: sparse.csr_matrix
    metadata: dict[str, object]


def normalize_graph(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    """执行对称图归一化 D^(-1/2) S D^(-1/2)。

    归一化抑制高度节点仅因连接多而获得过大的传播值，并保持对称输入的
    对称性。零度节点的缩放系数设为 0，避免无穷值。
    """

    matrix = matrix.tocsr().astype(np.float32)
    row_sum = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.zeros_like(row_sum, dtype=np.float32)
    nonzero = row_sum > 0
    scale[nonzero] = np.power(row_sum[nonzero], -0.5)
    diagonal = sparse.diags(scale, format="csr")
    result = (diagonal @ matrix @ diagonal).tocsr().astype(np.float32)
    result.eliminate_zeros()
    return result


def annotation_embedding(
    incidence: sparse.csr_matrix, rank: int, seed: int
) -> np.ndarray:
    """把稀疏注释矩阵压缩为固定维数的 L2 归一化表示。

    TF-IDF 降低常见 GO/HPO 条目的权重；随机截断 SVD 保留主要共同模式。
    当输入维数小于请求秩时以零填充，保证下游接口形状稳定。
    """

    tfidf = TfidfTransformer(norm="l2", sublinear_tf=True).fit_transform(incidence)
    # SVD 的分量数必须严格小于最短矩阵边；至少保留 2 维以避免退化。
    usable_rank = min(rank, max(2, min(tfidf.shape) - 1))
    embedding = TruncatedSVD(
        n_components=usable_rank,
        algorithm="randomized",
        n_iter=7,
        random_state=seed,
    ).fit_transform(tfidf)
    if usable_rank < rank:
        embedding = np.pad(embedding, ((0, 0), (0, rank - usable_rank)))
    return normalize(embedding.astype(np.float32), norm="l2").astype(np.float32)


def knn_similarity_graph(embedding: np.ndarray, k: int) -> sparse.csr_matrix:
    """基于余弦距离构建稀疏、对称的 k 近邻相似图。

    零向量表示节点没有相应注释，不参与近邻搜索，但最终仍获得自连接。
    近邻权重采用指数核，随后取与转置的逐元素最大值完成无向化。
    """

    n_nodes = embedding.shape[0]
    valid = np.linalg.norm(embedding, axis=1) > 1.0e-8
    valid_index = np.flatnonzero(valid)
    if valid_index.size == 0:
        return sparse.eye(n_nodes, dtype=np.float32, format="csr")
    # 查询结果包含节点自身，因此请求 k+1 个邻居。
    neighbors = min(k + 1, valid_index.size)
    model = NearestNeighbors(
        n_neighbors=neighbors,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    model.fit(embedding[valid_index])
    distances, indices = model.kneighbors(embedding[valid_index])
    rows = np.repeat(valid_index.astype(np.int32), neighbors)
    cols = valid_index[indices.reshape(-1)].astype(np.int32)
    weights = np.exp(-distances.reshape(-1) / 0.25).astype(np.float32)
    graph = sparse.csr_matrix((weights, (rows, cols)), shape=(n_nodes, n_nodes))
    graph = graph.maximum(graph.T).tocsr()
    graph.setdiag(1.0)
    graph.eliminate_zeros()
    return normalize_graph(graph)


def build_biological_views(
    data: HeterogeneousData,
    *,
    embedding_rank: int = 96,
    knn_k: int = 15,
    go_weight: float = 0.55,
    ppi_weight: float = 0.45,
    seed: int = 20260826,
) -> BiologicalViews:
    """生成 GO、HPO、PPI 视图及其固定权重融合图。

    Args:
        data: 已对齐的异构数据。
        embedding_rank: GO/HPO 截断 SVD 输出维数。
        knn_k: 每个有注释节点的近邻数量。
        go_weight: 基因融合图中的 GO 权重。
        ppi_weight: 基因融合图中的 PPI 权重。
        seed: 随机 SVD 的可复现种子。
    """

    if not np.isclose(go_weight + ppi_weight, 1.0):
        raise ValueError("go_weight and ppi_weight must sum to one")
    gene_go_embedding = annotation_embedding(data.gene_go, embedding_rank, seed)
    disease_hpo_embedding = annotation_embedding(
        data.disease_hpo, embedding_rank, seed + 1
    )
    go_graph = knn_similarity_graph(gene_go_embedding, knn_k)
    hpo_graph = knn_similarity_graph(disease_hpo_embedding, knn_k)
    ppi_graph = normalize_graph(data.ppi)
    gene_fused_graph = normalize_graph(
        go_weight * go_graph + ppi_weight * ppi_graph
    )
    # 疾病侧当前只有 HPO 一个固定视图，因此无需再做加权融合。
    disease_fused_graph = hpo_graph
    metadata = {
        "schema_version": 1,
        "source_sha256": data.source_sha256,
        "embedding_rank": embedding_rank,
        "knn_k": knn_k,
        "go_weight": go_weight,
        "ppi_weight": ppi_weight,
        "seed": seed,
    }
    return BiologicalViews(
        gene_go_embedding=gene_go_embedding,
        disease_hpo_embedding=disease_hpo_embedding,
        go_graph=go_graph,
        hpo_graph=hpo_graph,
        ppi_graph=ppi_graph,
        gene_fused_graph=gene_fused_graph,
        disease_fused_graph=disease_fused_graph,
        metadata=metadata,
    )


def save_biological_views(views: BiologicalViews, output_dir: str | Path) -> None:
    """保存稠密嵌入、稀疏图和构图元数据。"""

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "gene_go_embedding.npy", views.gene_go_embedding)
    np.save(output_dir / "disease_hpo_embedding.npy", views.disease_hpo_embedding)
    for name in (
        "go_graph",
        "hpo_graph",
        "ppi_graph",
        "gene_fused_graph",
        "disease_fused_graph",
    ):
        sparse.save_npz(output_dir / f"{name}.npz", getattr(views, name))
    (output_dir / "metadata.json").write_text(
        json.dumps(views.metadata, indent=2), encoding="utf-8"
    )


def load_biological_views(output_dir: str | Path) -> BiologicalViews:
    """从处理目录加载固定生物视图。"""

    output_dir = Path(output_dir).resolve()
    return BiologicalViews(
        gene_go_embedding=np.load(output_dir / "gene_go_embedding.npy"),
        disease_hpo_embedding=np.load(output_dir / "disease_hpo_embedding.npy"),
        go_graph=sparse.load_npz(output_dir / "go_graph.npz").tocsr(),
        hpo_graph=sparse.load_npz(output_dir / "hpo_graph.npz").tocsr(),
        ppi_graph=sparse.load_npz(output_dir / "ppi_graph.npz").tocsr(),
        gene_fused_graph=sparse.load_npz(
            output_dir / "gene_fused_graph.npz"
        ).tocsr(),
        disease_fused_graph=sparse.load_npz(
            output_dir / "disease_fused_graph.npz"
        ).tocsr(),
        metadata=json.loads(
            (output_dir / "metadata.json").read_text(encoding="utf-8")
        ),
    )


def load_or_build_biological_views(
    data: HeterogeneousData, output_dir: str | Path, **kwargs: object
) -> BiologicalViews:
    """参数和源哈希一致时复用生物视图缓存，否则重建。"""

    output_dir = Path(output_dir).resolve()
    expected = {
        "schema_version": 1,
        "source_sha256": data.source_sha256,
        "embedding_rank": int(kwargs.get("embedding_rank", 96)),
        "knn_k": int(kwargs.get("knn_k", 15)),
        "go_weight": float(kwargs.get("go_weight", 0.55)),
        "ppi_weight": float(kwargs.get("ppi_weight", 0.45)),
        "seed": int(kwargs.get("seed", 20260826)),
    }
    metadata_path = output_dir / "metadata.json"
    if metadata_path.is_file():
        cached = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached == expected:
            return load_biological_views(output_dir)
    views = build_biological_views(data, **expected_without_schema(expected))
    save_biological_views(views, output_dir)
    return views


def expected_without_schema(values: dict[str, object]) -> dict[str, object]:
    """移除只用于缓存校验、不能传给构建函数的元数据字段。"""

    return {key: value for key, value in values.items() if key not in {"schema_version", "source_sha256"}}
