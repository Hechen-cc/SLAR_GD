"""Extract the current model's frozen cancer cases without fitting a model.

The published MELGene analysis structure is followed; unpublished selection
and background settings are not inferred from its numerical results.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from .rank256_export import ARCHIVE_VERSION, FINAL_MODEL_NAMES, SIRER_MODEL
from .rank256_sirer import MODEL_VERSION

CASES = (
    ("lung_cancer", "C0007120", "肺癌"),
    ("gastric_cancer", "C0038356", "胃癌"),
    ("liver_cancer", "C2239176", "肝癌"),
)
TOP_K = 20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_tsv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class CaseInputs:
    rows: list[dict]
    backgrounds: dict[str, list[str]]
    manifest: dict


def extract_case_inputs(ranking_dir: Path, processed_dir: Path, *, cases=CASES,
                        top_k: int = TOP_K) -> CaseInputs:
    """Verify actual ranks/scores/known masks, then select exactly ranks 1..K.

    Only the case slices are loaded. Large full-disease arrays remain mapped.
    Older formats, smoke archives, incomplete output and entity drift fail closed.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    metadata_path = ranking_dir / "metadata.json"
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    settings = meta.get("settings", {})
    if meta.get("format_version") != ARCHIVE_VERSION:
        raise ValueError("需要 rank256-sirer-ranking-v1 正式排名，不能使用旧模型案例")
    if (meta.get("experiment_kind") != "final_full_retrain"
            or settings.get("smoke") is not False
            or settings.get("model_version") != MODEL_VERSION):
        raise ValueError("案例只接受当前模型的正式全数据排名，不能使用 smoke")
    if meta.get("status") != "complete":
        raise ValueError("正式排名尚未完成")
    if tuple(meta["model_names"]) != FINAL_MODEL_NAMES:
        raise ValueError("正式排名的模型分支不匹配")
    genes, diseases = meta["genes"], meta["diseases"]
    if len(set(genes)) != len(genes) or len(set(diseases)) != len(diseases):
        raise ValueError("排名包含重复实体")
    processed_meta = processed_dir / "metadata.json"
    source = json.loads(processed_meta.read_text(encoding="utf-8"))
    if genes != source["genes"] or diseases != source["diseases"]:
        raise ValueError("排名与基准的基因/疾病顺序不同")
    completed = np.load(ranking_dir / "completed.npy", mmap_mode="r")
    if completed.shape != (len(diseases),) or not np.all(completed):
        raise ValueError("排名完成标记不完整")
    ranks = np.load(ranking_dir / "ranks.npy", mmap_mode="r")
    scores = np.load(ranking_dir / "scores.npy", mmap_mode="r")
    expected = (len(FINAL_MODEL_NAMES), len(diseases), len(genes))
    if ranks.shape != expected or scores.shape != expected or ranks.dtype.kind not in "ui":
        raise ValueError("排名数组与元数据不匹配")
    association_path = processed_dir / "association.npz"
    association = sparse.load_npz(association_path).tocsc()
    if association.shape != (len(genes), len(diseases)):
        raise ValueError("基准关联矩阵维度不匹配")
    model_index = FINAL_MODEL_NAMES.index(SIRER_MODEL)
    rows, backgrounds, case_manifest = [], {}, {}
    for case_name, disease_id, disease_name in cases:
        if disease_id not in diseases:
            raise ValueError(f"排名中缺少预先选定的疾病 {disease_id}")
        disease = diseases.index(disease_id)
        known = np.zeros(len(genes), dtype=bool)
        known[association.indices[association.indptr[disease]:association.indptr[disease + 1]]] = True
        candidates = np.flatnonzero(~known)
        if len(candidates) < top_k:
            raise ValueError(f"未知候选数不足 {top_k}: {disease_id}")
        # Check every branch on this disease, including tie handling by gene index.
        for branch in range(len(FINAL_MODEL_NAMES)):
            r, s = np.asarray(ranks[branch, disease]), np.asarray(scores[branch, disease])
            if np.any(r[known] != 0) or not np.isnan(s[known]).all():
                raise ValueError("基准已知关联未按约定排除")
            if not np.isfinite(s[candidates]).all():
                raise ValueError("未知候选存在缺失或非有限分数")
            order = candidates[np.lexsort((candidates, -s[candidates]))]
            if not np.array_equal(r[order], np.arange(1, len(order) + 1)):
                raise ValueError("候选排名不连续或与原始预测分数不一致")
        r, s = np.asarray(ranks[model_index, disease]), np.asarray(scores[model_index, disease])
        order = candidates[np.argsort(r[candidates])[:top_k]]
        for gene in order:
            rows.append({"case_name": case_name, "disease_id": disease_id,
                         "disease_name": disease_name, "model": SIRER_MODEL,
                         "gene_index": int(gene), "gene_symbol": genes[gene],
                         "rank": int(r[gene]), "score": float(s[gene]),
                         "benchmark_known": 0})
        backgrounds[case_name] = [genes[g] for g in candidates]
        case_manifest[case_name] = {
            "disease_id": disease_id, "disease_name": disease_name,
            "known_excluded": int(known.sum()), "unknown_background_count": len(candidates),
            "genes_in_rank_order": [genes[g] for g in order],
            "case_rank_slice_sha256": hashlib.sha256(r.tobytes()).hexdigest(),
            "case_score_slice_sha256": hashlib.sha256(s.tobytes()).hexdigest(),
        }
    return CaseInputs(rows, backgrounds, {
        "format_version": "rank256-melgene-case-inputs-v1", "model_version": MODEL_VERSION,
        "model": SIRER_MODEL, "top_k": top_k,
        "selection": f"all benchmark-known associations excluded per disease, then ranks 1..{top_k}",
        "cases": case_manifest, "ranking_dir": str(ranking_dir.resolve()),
        "ranking_metadata_sha256": sha256(metadata_path),
        "processed_metadata_sha256": sha256(processed_meta),
        "association_sha256": sha256(association_path),
        "training_performed": False, "evidence_status": "pending_new_candidate_review",
    })


def validate_kegg_table(path: Path, predicted: list[str], *, cutoff: float = .05,
                        limit: int = 20, symbol_aliases: dict[str, str] | None = None) -> list[dict]:
    """Validate a complete ShinyGO export, then select by ascending FDR.

    FDR/BH is deliberately retained as in the previous figure. It must never
    be relabelled as nominal P. With fewer significant terms we show fewer rows.
    Aliases must be explicitly supplied and documented, never guessed.
    """
    aliases = symbol_aliases or {}
    allowed = {aliases.get(g, g) for g in predicted}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"Enrichment FDR", "nGenes", "Fold Enrichment", "Pathway", "Genes"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("请提供包含 Genes 列的 ShinyGO 完整 KEGG CSV 原始表")
        rows = list(reader)
    result, seen = [], set()
    for row in rows:
        fdr, fold = float(row["Enrichment FDR"]), float(row["Fold Enrichment"])
        symbols = row["Genes"].split()
        normalized = [aliases.get(g, g) for g in symbols]
        if (not math.isfinite(fdr) or not 0 < fdr <= 1
                or not math.isfinite(fold) or fold <= 0):
            raise ValueError("KEGG FDR/富集倍数无效，不能任意截断或改写数值")
        if len(symbols) != int(row["nGenes"]) or len(set(normalized)) != len(normalized):
            raise ValueError("KEGG 命中数与唯一基因列表不符")
        if set(normalized) - allowed:
            raise ValueError("KEGG 命中列表含新版 Top-20 以外的基因，需核对版本或别名")
        if row["Pathway"] in seen:
            raise ValueError("KEGG 表包含重复通路")
        seen.add(row["Pathway"])
        if fdr < cutoff:
            result.append(row)
    return sorted(result, key=lambda row: (float(row["Enrichment FDR"]), row["Pathway"]))[:limit]
