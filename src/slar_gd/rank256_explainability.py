"""Frozen-model attribution mathematics and resumable Tree SHAP calculation.

No training or ranking-performance metrics are called by this module.
Group values are sums of signed column SHAP values, not a new grouped game.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

VERSION = "rank256-frozen-explainability-v1"
MODEL_VERSION = "sirer-rank256-30-v1"
GROUPS = {
    "directional_propagation": (0, 1, 2, 3),
    "matrix_completion": (4,),
    "weighted_path": (5,),
    "literature": tuple(range(6, 23)),
    "source_statistics": (23, 24),
    "wording_composition": tuple(range(25, 30)),
}
GROUP_LABELS = (
    "Directional propagation", "Matrix completion", "Weighted paths",
    "Literature representation", "Source statistics", "Wording composition",
)
ATTRIBUTE_LABELS = (
    "Literature source count", "Statements per PMID", "Causal wording",
    "Associative wording", "Uncertain wording", "Negation wording", "Cue coexistence",
)
CASES = (("lung_cancer", "C0007120", "Lung cancer"),
         ("gastric_cancer", "C0038356", "Gastric cancer"),
         ("liver_cancer", "C2239176", "Liver cancer"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_arrays(folder, stem, arrays, identity, details=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (stem + ".npz")
    temporary = path.with_suffix(".npz.tmp")
    for value in arrays.values():
        if np.asarray(value).dtype.hasobject:
            raise ValueError("Object arrays are forbidden in attribution snapshots")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    metadata = dict(identity=identity, arrays_sha256=sha256(path),
                    shapes={k: list(np.shape(v)) for k, v in arrays.items()}, details=details or {})
    atomic_json(folder / (stem + ".json"), metadata)
    return metadata


def load_arrays(folder, stem, identity):
    folder = Path(folder)
    meta_path, path = folder / (stem + ".json"), folder / (stem + ".npz")
    if not meta_path.exists():
        return None
    metadata = read_json(meta_path)
    if metadata["identity"] != identity or not path.is_file() or sha256(path) != metadata["arrays_sha256"]:
        raise ValueError(f"Attribution snapshot changed: {path}; preserve it and use a new output directory")
    with np.load(path, allow_pickle=False) as payload:
        arrays = {k: payload[k] for k in payload.files}
    if {k: list(v.shape) for k, v in arrays.items()} != metadata["shapes"]:
        raise ValueError(f"Attribution snapshot shapes differ: {path}")
    return arrays, metadata


def validate_output(root, output, protected):
    root, output = Path(root).resolve(), Path(output).resolve()
    forbidden = [root / n for n in ("data", "src", "run_py", "tests", "docs", "manuscript", "对比试验")]
    forbidden += [Path(p).resolve() for p in protected]
    if output == root or output in root.parents:
        raise ValueError("Output must be a separate experiment directory")
    for path in forbidden:
        if output == path or output in path.parents or path in output.parents:
            raise ValueError(f"Output overlaps protected input: {path}")


def group_values(phi):
    phi = np.asarray(phi, dtype=np.float64)
    if phi.ndim != 2 or phi.shape[1] != 30 or not np.isfinite(phi).all():
        raise ValueError("Require finite N x 30 SHAP values")
    result = np.column_stack([phi[:, columns].sum(axis=1) for columns in GROUPS.values()])
    if not np.allclose(result.sum(axis=1), phi.sum(axis=1), rtol=1e-12, atol=1e-12):
        raise ValueError("Grouped attribution lost additivity")
    return result


def disease_macro(values, diseases):
    """First average samples within disease, then give diseases equal weight."""
    values, diseases = np.asarray(values, dtype=np.float64), np.asarray(diseases)
    if values.ndim != 2 or diseases.shape != (len(values),) or not len(values) or not np.isfinite(values).all():
        raise ValueError("Empty or unaligned disease-macro inputs")
    return np.mean([values[diseases == disease].mean(axis=0) for disease in np.unique(diseases)], axis=0)


def select_queries(queries, count, seed, fold):
    ordered = sorted(queries, key=lambda q: q[0])
    if count < 1 or not ordered or len({int(q[0]) for q in ordered}) != len(ordered):
        raise ValueError("Invalid query sampling population")
    rng = np.random.default_rng(np.random.SeedSequence([seed, fold, 7901]))
    ids = sorted(rng.choice(len(ordered), size=min(count, len(ordered)), replace=False).tolist())
    return [ordered[i] for i in ids]


def sample_candidate_rows(genes, counts, n_uniform, n_statement, seed, fold, disease):
    genes, counts = np.asarray(genes), np.asarray(counts)
    if (genes.ndim != 1 or counts.shape != (len(genes), 7) or not len(genes)
            or len(np.unique(genes)) != len(genes) or n_uniform < 1 or n_statement < 0):
        raise ValueError("Invalid candidate sampling inputs")
    def sample(eligible, number, role):
        rng = np.random.default_rng(np.random.SeedSequence([seed, fold, int(disease), role]))
        return np.sort(rng.choice(eligible, size=min(number, len(eligible)), replace=False))
    uniform = sample(np.arange(len(genes)), n_uniform, 7902)
    # This diagnostic stratum is NEVER pooled into the uniform global estimate.
    covered = sample(np.flatnonzero(counts[:, 0] > 0), n_statement, 7903)
    return uniform, covered


def validate_additivity(phi, base, raw, probability):
    phi, raw, probability = map(lambda a: np.asarray(a, dtype=np.float64), (phi, raw, probability))
    if (phi.ndim != 2 or phi.shape[1] != 30 or raw.shape != (len(phi),)
            or probability.shape != raw.shape or not np.isfinite(phi).all()
            or not np.isfinite(raw).all() or not np.isfinite(probability).all() or not np.isfinite(base)):
        raise ValueError("Invalid binary-model SHAP output")
    residual = np.abs(float(base) + phi.sum(axis=1) - raw)
    if not np.all(residual <= 1e-7 * np.maximum(1, np.abs(raw))):
        raise ValueError(f"SHAP values do not reconstruct the original raw score: max_error={residual.max()}")
    from scipy.special import expit
    if not np.allclose(expit(raw), probability, rtol=1e-12, atol=1e-12):
        raise ValueError("The frozen classifier is not using the expected binary logistic link")
    return float(residual.max(initial=0))


def explain_snapshot(folder, identity, features, model_loader, batch_size=256, explainer_factory=None):
    """Resume hashed chunks, loading the frozen model only for missing chunks."""
    folder, features = Path(folder), np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 30 or not len(features) or batch_size < 1:
        raise ValueError("Invalid attribution batch")
    pieces, model, explainer = [], None, None
    maximum_error, expected_base = 0.0, None
    for begin in range(0, len(features), batch_size):
        end = min(begin + batch_size, len(features))
        key = f"shap_{begin:07d}_{end:07d}"
        chunk_identity = dict(identity, begin=begin, end=end)
        cached = load_arrays(folder, key, chunk_identity)
        if cached is None:
            if model is None:
                model = model_loader()
                if explainer_factory is None:
                    import shap
                    explainer = shap.TreeExplainer(model, model_output="raw", feature_perturbation="tree_path_dependent")
                else:
                    explainer = explainer_factory(model)
            x = np.ascontiguousarray(features[begin:end])
            phi = np.asarray(explainer.shap_values(x, check_additivity=True), dtype=np.float64)
            base = np.asarray(explainer.expected_value, dtype=np.float64)
            if base.size != 1:
                raise ValueError("Require one binary raw-score SHAP output")
            base = float(base.reshape(-1)[0])
            raw, probability = model.decision_function(x), model.predict_proba(x)[:, 1]
            error = validate_additivity(phi, base, raw, probability)
            values = dict(phi=phi, raw=np.asarray(raw), probability=np.asarray(probability), base=np.array([base]))
            metadata = save_arrays(folder, key, values, chunk_identity, {"max_additivity_error": error})
        else:
            values, metadata = cached
            error = validate_additivity(values["phi"], values["base"][0], values["raw"], values["probability"])
        if values["phi"].shape != (end - begin, 30):
            raise ValueError("Cached SHAP chunk length differs")
        base = float(values["base"][0])
        if expected_base is not None and not np.isclose(expected_base, base, rtol=0, atol=1e-12):
            raise ValueError("SHAP background baseline changed between chunks")
        expected_base = base
        maximum_error = max(maximum_error, error)
        pieces.append(values)
        print(f"attribution_rows={end}/{len(features)} max_additivity_error={maximum_error:.3g}", flush=True)
    return dict(phi=np.vstack([p["phi"] for p in pieces]),
                raw=np.concatenate([p["raw"] for p in pieces]),
                probability=np.concatenate([p["probability"] for p in pieces]),
                base=np.array([expected_base]), max_additivity_error=np.array([maximum_error]))


def attribution_contrast(phi_a, phi_b, raw_a, raw_b):
    delta = np.asarray(phi_a, dtype=float) - np.asarray(phi_b, dtype=float)
    if delta.shape != (30,) or not np.isclose(delta.sum(), raw_a - raw_b, rtol=1e-7, atol=1e-7):
        raise ValueError("Pairwise attributions do not reconstruct the raw-score difference")
    return group_values(delta[None, :])[0]
