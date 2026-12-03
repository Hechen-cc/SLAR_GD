"""Project LORE pair embeddings onto a fold-wise PCA space for QREC/HGB."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

LORE_PCA_DIM = 16
LORE_FEATURE_NAMES = tuple(
    f"文献向量PCA{index}" for index in range(1, LORE_PCA_DIM + 1)
) + ("文献向量覆盖标记",)
LORE_FEATURE_COUNT = len(LORE_FEATURE_NAMES)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def candidate_lookup_paths() -> list[Path]:
    root = _project_root()
    return [
        root / "data" / "processed" / "lore" / "pair_embedding_lookup.npz",
        Path("/root/autodl-tmp/data/processed/lore/pair_embedding_lookup.npz"),
        root.parent / "HGB-LORE-GDA" / "data" / "processed" / "lore" / "pair_embedding_lookup.npz",
        root.parent / "POMSR-GDA" / "data" / "processed" / "lore" / "pair_embedding_lookup.npz",
        Path(r"D:\基因方向\新\POMSR-GDA\data\processed\lore\pair_embedding_lookup.npz"),
    ]


def resolve_lore_lookup(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        path = Path(explicit)
        return path if path.is_file() else None
    for path in candidate_lookup_paths():
        if path.is_file():
            return path
    return None


@dataclass
class LoreProjector:
    """Map (gene, disease) indices to 16 PCA dimensions plus a coverage flag."""

    n_diseases: int
    keys: np.ndarray
    embeddings: np.ndarray
    pca: PCA | None = None
    n_components: int = LORE_PCA_DIM

    @classmethod
    def load(cls, path: Path, *, n_diseases: int) -> "LoreProjector":
        payload = np.load(path)
        gene_index = np.asarray(payload["gene_index"], dtype=np.int64)
        disease_index = np.asarray(payload["disease_index"], dtype=np.int64)
        embedding = np.asarray(payload["embedding"])
        if embedding.ndim != 2 or embedding.shape[1] < LORE_PCA_DIM:
            raise ValueError("LORE lookup embeddings are too narrow for PCA")
        keys = gene_index * int(n_diseases) + disease_index
        order = np.argsort(keys, kind="stable")
        return cls(
            n_diseases=int(n_diseases),
            keys=keys[order],
            embeddings=np.ascontiguousarray(embedding[order]),
        )

    def _lookup(self, gene_ids: np.ndarray, disease_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        genes = np.asarray(gene_ids, dtype=np.int64)
        diseases = np.asarray(disease_ids, dtype=np.int64)
        if genes.shape != diseases.shape:
            raise ValueError("gene and disease ids must align")
        query = genes * self.n_diseases + diseases
        positions = np.searchsorted(self.keys, query)
        found = positions < len(self.keys)
        found &= self.keys[np.minimum(positions, len(self.keys) - 1)] == query
        vectors = np.zeros((len(query), self.embeddings.shape[1]), dtype=np.float32)
        if found.any():
            vectors[found] = np.asarray(
                self.embeddings[positions[found]], dtype=np.float32
            )
        return vectors, found.astype(np.float32)

    def fit(
        self, gene_ids: np.ndarray, disease_ids: np.ndarray, *, seed: int = 20260826
    ) -> "LoreProjector":
        vectors, found = self._lookup(gene_ids, disease_ids)
        covered = vectors[found > 0]
        self.n_components = LORE_PCA_DIM
        components = min(self.n_components, covered.shape[0], covered.shape[1])
        if components < 1:
            raise ValueError("no training pairs have LORE embeddings to fit PCA")
        self.n_components = int(components)
        self.pca = PCA(
            n_components=self.n_components,
            svd_solver="randomized" if covered.shape[0] > 16 else "full",
            random_state=seed,
        )
        self.pca.fit(covered)
        print(
            f"lore_pca_fit covered={len(covered)}/{len(found)} components={self.n_components}",
            flush=True,
        )
        return self

    def transform(self, gene_ids: np.ndarray, disease_ids: np.ndarray) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("LoreProjector.fit must run before transform")
        vectors, found = self._lookup(gene_ids, disease_ids)
        projected = np.zeros((len(found), LORE_PCA_DIM), dtype=np.float32)
        if found.any():
            reduced = self.pca.transform(vectors[found > 0]).astype(np.float32)
            projected[found > 0, : reduced.shape[1]] = reduced
        return np.column_stack((projected, found)).astype(np.float32)


def append_lore_features(
    features: np.ndarray,
    gene_ids: np.ndarray,
    disease_ids: np.ndarray,
    projector: LoreProjector,
) -> np.ndarray:
    lore = projector.transform(gene_ids, disease_ids)
    values = np.asarray(features, dtype=np.float32)
    if lore.shape[1] != LORE_FEATURE_COUNT:
        raise ValueError("unexpected LORE feature width")
    return np.hstack((values, lore)).astype(np.float32)
