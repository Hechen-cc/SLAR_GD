"""读取、对齐并缓存 HerGePred 异构生物数据。

本模块把四份原始二元关系文件统一为 SciPy 稀疏矩阵。基准节点集合只由
DisGeNET 关联文件确定，PPI、GO、HPO 中的额外节点会被过滤，以保证不同
辅助数据不会改变预测任务的基因和疾病范围。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse


RAW_FILES = {
    "association": "DisGeNet_dis_gene.txt",
    "ppi": "blab_ppi2016.txt",
    "gene_go": "homo_gene_GO.txt",
    "disease_hpo": "HPO&Orphanet_dis_symp.txt",
}


@dataclass(frozen=True)
class HeterogeneousData:
    """一份已经完成编号对齐的异构生物数据。

    所有矩阵共享 genes 和 diseases 中的连续整数下标：association 的行是
    基因、列是疾病；ppi 为基因方阵；gene_go 和 disease_hpo 分别是注释
    关联矩阵。使用不可变 dataclass 可防止实验过程中意外替换数据成员。
    """

    genes: tuple[str, ...]
    diseases: tuple[str, ...]
    go_terms: tuple[str, ...]
    hpo_terms: tuple[str, ...]
    association: sparse.csr_matrix
    ppi: sparse.csr_matrix
    gene_go: sparse.csr_matrix
    disease_hpo: sparse.csr_matrix
    source_sha256: str

    @property
    def n_genes(self) -> int:
        """返回基准基因数量。"""

        return len(self.genes)

    @property
    def n_diseases(self) -> int:
        """返回基准疾病数量。"""

        return len(self.diseases)


def _read_pairs(path: Path) -> list[tuple[str, str]]:
    """读取制表符分隔文件的前两列。

    空行会被忽略；不足两列的数据行直接报错，避免静默生成错位矩阵。
    PPI 文件的第三列证据来源当前不参与建模。
    """

    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) < 2:
                raise ValueError(f"{path}:{line_number} has fewer than two columns")
            left, right = fields[0].strip(), fields[1].strip()
            if left and right:
                pairs.append((left, right))
    return pairs


def source_sha256(raw_dir: Path) -> str:
    """计算四份建模原始文件的联合 SHA256。

    哈希同时包含逻辑键、文件名和文件内容，因此文件替换或重命名都会使
    缓存失效。原始十折 JSON 不在 RAW_FILES 中，故不包含在此哈希内。
    """

    digest = hashlib.sha256()
    for key in sorted(RAW_FILES):
        path = raw_dir / RAW_FILES[key]
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(key.encode("utf-8"))
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _rectangular_matrix(
    pairs: list[tuple[str, str]],
    row_index: dict[str, int],
    col_index: dict[str, int],
) -> sparse.csr_matrix:
    """把二元关系转换成去重后的二部稀疏矩阵。

    只保留同时存在于给定行、列索引中的关系。集合推导式先去重，确保
    每个非零位置严格为 1，而不是重复记录的累计次数。
    """

    selected = {
        (row_index[left], col_index[right])
        for left, right in pairs
        if left in row_index and right in col_index
    }
    if not selected:
        return sparse.csr_matrix((len(row_index), len(col_index)), dtype=np.float32)
    rows, cols = zip(*sorted(selected))
    values = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix(
        (values, (np.asarray(rows), np.asarray(cols))),
        shape=(len(row_index), len(col_index)),
        dtype=np.float32,
    )


def _symmetric_matrix(
    pairs: list[tuple[str, str]], index: dict[str, int]
) -> sparse.csr_matrix:
    """构造带自连接的对称 PPI 邻接矩阵。

    原始自环会被忽略，普通边显式加入正反两个方向，最后统一把对角线设为
    1。自连接保证孤立基因在后续归一化传播中仍能保留自身信息。
    """

    edges: set[tuple[int, int]] = set()
    for left, right in pairs:
        if left not in index or right not in index:
            continue
        i, j = index[left], index[right]
        if i == j:
            continue
        edges.add((i, j))
        edges.add((j, i))
    if not edges:
        return sparse.eye(len(index), dtype=np.float32, format="csr")
    rows, cols = zip(*sorted(edges))
    values = np.ones(len(rows), dtype=np.float32)
    matrix = sparse.csr_matrix(
        (values, (np.asarray(rows), np.asarray(cols))),
        shape=(len(index), len(index)),
        dtype=np.float32,
    )
    matrix.setdiag(1.0)
    matrix.eliminate_zeros()
    return matrix


def build_heterogeneous_data(raw_dir: str | Path) -> HeterogeneousData:
    """从原始目录构建编号一致的异构数据对象。

    Returns:
        包含固定节点顺序、四个稀疏矩阵和源数据哈希的数据对象。

    Raises:
        FileNotFoundError: 任一必需原始文件不存在。
        ValueError: 原始文件中出现不足两列的非空行。
    """

    raw_dir = Path(raw_dir).resolve()
    association_pairs = _read_pairs(raw_dir / RAW_FILES["association"])
    ppi_pairs = _read_pairs(raw_dir / RAW_FILES["ppi"])
    gene_go_pairs = _read_pairs(raw_dir / RAW_FILES["gene_go"])
    disease_hpo_pairs = _read_pairs(raw_dir / RAW_FILES["disease_hpo"])

    # 基准宇宙只由 DisGeNET 定义。辅助数据必须限制在该宇宙内，否则不同
    # GO/PPI/HPO 文件可能悄悄增加节点，使不同实验不再评价同一个任务。
    diseases = tuple(sorted({disease for disease, _ in association_pairs}))
    genes = tuple(sorted({gene for _, gene in association_pairs}))
    disease_index = {name: i for i, name in enumerate(diseases)}
    gene_index = {name: i for i, name in enumerate(genes)}

    go_terms = tuple(
        sorted({term for gene, term in gene_go_pairs if gene in gene_index})
    )
    hpo_terms = tuple(
        sorted({term for disease, term in disease_hpo_pairs if disease in disease_index})
    )
    go_index = {name: i for i, name in enumerate(go_terms)}
    hpo_index = {name: i for i, name in enumerate(hpo_terms)}

    # 原始关联文件是“疾病、基因”顺序，而模型统一使用“基因、疾病”。
    association = _rectangular_matrix(
        [(gene, disease) for disease, gene in association_pairs],
        gene_index,
        disease_index,
    )
    return HeterogeneousData(
        genes=genes,
        diseases=diseases,
        go_terms=go_terms,
        hpo_terms=hpo_terms,
        association=association,
        ppi=_symmetric_matrix(ppi_pairs, gene_index),
        gene_go=_rectangular_matrix(gene_go_pairs, gene_index, go_index),
        disease_hpo=_rectangular_matrix(
            disease_hpo_pairs, disease_index, hpo_index
        ),
        source_sha256=source_sha256(raw_dir),
    )


def save_processed(data: HeterogeneousData, output_dir: str | Path) -> None:
    """把稀疏矩阵和稳定下标顺序写入处理目录。

    矩阵使用 NPZ 节省空间；名称列表与数据哈希保存在 UTF-8 JSON 中。
    两类文件必须成套移动，否则整数下标将无法还原为原始名称。
    """

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output_dir / "association.npz", data.association)
    sparse.save_npz(output_dir / "ppi.npz", data.ppi)
    sparse.save_npz(output_dir / "gene_go.npz", data.gene_go)
    sparse.save_npz(output_dir / "disease_hpo.npz", data.disease_hpo)
    metadata = {
        "genes": data.genes,
        "diseases": data.diseases,
        "go_terms": data.go_terms,
        "hpo_terms": data.hpo_terms,
        "source_sha256": data.source_sha256,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )


def load_processed(output_dir: str | Path) -> HeterogeneousData:
    """加载由 save_processed 生成的数据缓存。"""

    output_dir = Path(output_dir).resolve()
    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    return HeterogeneousData(
        genes=tuple(metadata["genes"]),
        diseases=tuple(metadata["diseases"]),
        go_terms=tuple(metadata["go_terms"]),
        hpo_terms=tuple(metadata["hpo_terms"]),
        association=sparse.load_npz(output_dir / "association.npz").tocsr(),
        ppi=sparse.load_npz(output_dir / "ppi.npz").tocsr(),
        gene_go=sparse.load_npz(output_dir / "gene_go.npz").tocsr(),
        disease_hpo=sparse.load_npz(output_dir / "disease_hpo.npz").tocsr(),
        source_sha256=str(metadata["source_sha256"]),
    )


def load_or_build(
    raw_dir: str | Path, processed_dir: str | Path
) -> HeterogeneousData:
    """在源哈希一致时读取缓存，否则从原始文件重建。

    该函数是数据准备入口；哈希判断使重复实验无需反复解析原始文本，同时
    防止原始数据变化后继续使用旧矩阵。
    """

    raw_dir, processed_dir = Path(raw_dir).resolve(), Path(processed_dir).resolve()
    metadata = processed_dir / "metadata.json"
    current_hash = source_sha256(raw_dir)
    if metadata.is_file():
        cached = json.loads(metadata.read_text(encoding="utf-8"))
        if cached.get("source_sha256") == current_hash:
            return load_processed(processed_dir)
    data = build_heterogeneous_data(raw_dir)
    save_processed(data, processed_dir)
    return data


def audit(data: HeterogeneousData) -> dict[str, object]:
    """汇总数据规模、稀疏度、覆盖率和关联数量中位数。

    返回值只包含 JSON 可序列化标量，便于写入实验结果和版本清单。
    """

    gene_association_count = np.asarray(data.association.sum(axis=1)).ravel()
    disease_association_count = np.asarray(data.association.sum(axis=0)).ravel()
    return {
        "shape_gene_by_disease": [data.n_genes, data.n_diseases],
        "associations": int(data.association.nnz),
        "density": float(data.association.nnz / np.prod(data.association.shape)),
        "ppi_directed_with_self_loops": int(data.ppi.nnz),
        "gene_go_annotations": int(data.gene_go.nnz),
        "disease_hpo_annotations": int(data.disease_hpo.nnz),
        "go_terms": len(data.go_terms),
        "hpo_terms": len(data.hpo_terms),
        "gene_association_count_median": float(
            np.median(gene_association_count)
        ),
        "disease_association_count_median": float(
            np.median(disease_association_count)
        ),
        "genes_without_go": int(np.sum(np.asarray(data.gene_go.sum(axis=1)).ravel() == 0)),
        "diseases_without_hpo": int(
            np.sum(np.asarray(data.disease_hpo.sum(axis=1)).ravel() == 0)
        ),
        "source_sha256": data.source_sha256,
    }
