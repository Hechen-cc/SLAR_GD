"""Full-model, one-parameter-at-a-time sensitivity for MELGene-style plots.

This experiment retains the frozen SIRER input and training protocol. It
changes learning rate, same-disease unknown sampling, or L2 regularization.
The grid describes sensitivity; it does not select a replacement main model.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path


VERSION = "sirer-parameter-sensitivity-v1"
ANCHOR_ID = "anchor"
ANCHOR_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 320,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 0.5,
    "same_disease_repeats": 2,
}
AXES = {
    "learning_rate": (0.01, 0.03, 0.05, 0.07, 0.1),
    "same_disease_repeats": (0, 1, 2, 3, 4),
    "l2_regularization": (0.0, 0.1, 0.5, 1.0, 2.0),
}
PLOT_METRICS = ("AP", "MRR", "P@1", "R@10")
METRIC_KS = (1, 3, 10, 20, 50)
METRIC_NAMES = ("AP", "MRR") + tuple(
    f"{name}@{k}"
    for k in METRIC_KS
    for name in ("AP", "APmin", "P", "R", "F1", "HR")
)


@dataclass(frozen=True)
class Setting:
    setting_id: str
    axis: str
    value: float | int | None
    params: dict

    def record(self) -> dict:
        return asdict(self)


def setting_for(axis: str, value: float | int) -> str:
    if value == ANCHOR_PARAMS[axis]:
        return ANCHOR_ID
    return f"{axis}_{value:g}"


def settings_grid() -> tuple[Setting, ...]:
    settings = [Setting(ANCHOR_ID, "anchor", None, dict(ANCHOR_PARAMS))]
    for axis, values in AXES.items():
        for value in values:
            if value == ANCHOR_PARAMS[axis]:
                continue
            params = dict(ANCHOR_PARAMS)
            params[axis] = value
            settings.append(Setting(setting_for(axis, value), axis, value, params))
    return tuple(settings)


def effective_params(setting: Setting, smoke: bool) -> dict:
    params = dict(setting.params)
    if smoke:
        params["max_iter"] = 2
    return params


def fit_setting(features, batch, setting: Setting, fold_seed: int, smoke: bool):
    """Subset nested sampling blocks, then fit with the official SIRER seed.

The maximum-sampling batch is built in the original order. Selecting earlier
repeat blocks preserves exactly the rows/order of a separate call with fewer
repeats, including the anchor (one uniform + two same-disease unknowns).
"""
    import numpy as np
    from .experiments import SAMPLE_POSITIVE, SAMPLE_UNIFORM, SAMPLE_SAME_DISEASE
    from .fusion import _base_models, balance_train_indices

    params = effective_params(setting, smoke)
    repeats = int(params.pop("same_disease_repeats"))
    allowed = {SAMPLE_POSITIVE, SAMPLE_UNIFORM, SAMPLE_SAME_DISEASE}
    if set(batch.sample_types.tolist()) - allowed:
        raise ValueError("unexpected sampling block in sensitivity batch")
    keep = (batch.sample_types != SAMPLE_SAME_DISEASE) | (batch.repeat_ids <= repeats)
    x = np.asarray(features[keep], dtype=np.float32)
    y = np.asarray(batch.labels[keep], dtype=np.int8)
    if x.ndim != 2 or x.shape[1] != 38 or not np.isfinite(x).all():
        raise ValueError("sensitivity requires finite full-model 38-column features")
    positive_count = int(np.sum(y == 1))
    unknown_count = int(np.sum(y == 0))
    if positive_count < 1 or unknown_count != positive_count * (1 + repeats):
        raise ValueError("sampling counts do not match one uniform + r same-disease blocks")
    seed = int(fold_seed) + 3001
    model = _base_models(seed, fast=True)["histogram_boosting"]
    model.set_params(**params, early_stopping=False)
    rows = balance_train_indices(np.arange(len(y), dtype=np.int64), y, seed + 97)
    model.fit(x[rows], y[rows])
    return model, {
        "setting": setting.record(),
        "effective_params": effective_params(setting, smoke),
        "model_seed": seed,
        "balance_seed": seed + 97,
        "input_width": int(x.shape[1]),
        "positive_rows": positive_count,
        "uniform_unknown_rows": positive_count,
        "same_disease_unknown_rows": positive_count * repeats,
        "unknown_rows": unknown_count,
        "balanced_rows": int(len(rows)),
        "early_stopping": False,
    }


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def contract_digest(contract: dict) -> str:
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode("utf-8")).hexdigest()


def validate_metrics(metrics: dict, *, upper_bound: float = 1.0) -> None:
    if set(metrics) != set(METRIC_NAMES):
        raise ValueError("missing or unexpected ranking metrics")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or not 0 <= value <= upper_bound + 1e-7
        for value in metrics.values()
    ):
        raise ValueError("ranking metrics are non-finite or out of range")


def validate_report(report: dict, digest: str, fold: int) -> None:
    if report.get("contract_sha256") != digest or report.get("fold") != fold:
        raise ValueError(f"fold {fold}: result contract mismatch")
    if report.get("version") != VERSION or report.get("status") != "complete":
        raise ValueError(f"fold {fold}: incomplete or incompatible result")
    if not isinstance(report.get("evaluated_diseases"), int) or report["evaluated_diseases"] <= 0:
        raise ValueError(f"fold {fold}: no evaluated diseases")
    if set(report.get("settings", {})) != {s.setting_id for s in settings_grid()}:
        raise ValueError(f"fold {fold}: incomplete parameter grid")
    for setting in settings_grid():
        block = report["settings"][setting.setting_id]
        if block.get("setting") != setting.record():
            raise ValueError(f"fold {fold}: altered parameter record")
        validate_metrics(block["macro"])


def summarize(reports: list[dict], manifest: dict) -> dict:
    import numpy as np

    reports = sorted(reports, key=lambda report: report["fold"])
    completed = [report["fold"] for report in reports]
    rows = []
    for setting in settings_grid():
        if not reports:
            break
        metrics = {}
        for name in METRIC_NAMES:
            values = np.asarray([r["settings"][setting.setting_id]["macro"][name] for r in reports])
            anchors = np.asarray([r["settings"][ANCHOR_ID]["macro"][name] for r in reports])
            deltas = values - anchors
            metrics[name] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "fold_values": values.tolist(),
                "delta_vs_anchor_mean": float(deltas.mean()),
                "delta_vs_anchor_std": float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0,
                "paired_delta_values": deltas.tolist(),
            }
        rows.append({**setting.record(), "folds": len(reports), "metrics": metrics})
    return {
        "version": VERSION,
        "model": "HGB-LORE-GDA",
        "contract_sha256": manifest["contract_sha256"],
        "experiment_kind": "smoke_only" if manifest["contract"]["smoke"] else "parameter_sensitivity",
        "status": "complete" if len(reports) == manifest["folds_requested"] else "partial",
        "folds_requested": manifest["folds_requested"],
        "folds_completed": len(reports),
        "completed_fold_ids": completed,
        "settings_completed": len(reports) * len(settings_grid()),
        "settings_per_fold": len(settings_grid()),
        "std_ddof": 1,
        "axes": {axis: list(values) for axis, values in AXES.items()},
        "anchor_params": ANCHOR_PARAMS,
        "plot_metrics": list(PLOT_METRICS),
        "selection_policy": "Frozen anchor retained; grid test scores do not choose a new main model.",
        "summary": rows,
        "fold_reports": reports,
    }


@contextmanager
def exclusive_run_lock(directory: Path):
    """OS lock is released automatically after a crash or server reboot."""
    import os

    path = directory / ".run.lock"
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise SystemExit(f"another sensitivity run is using {directory}") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
