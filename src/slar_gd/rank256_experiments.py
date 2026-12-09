"""Main evaluation, component ablation and sensitivity for the current model."""

from dataclasses import asdict, dataclass
import hashlib

from .rank256_sirer import (
    MODEL_VERSION, RAW_COLUMNS, FEATURE_NAMES, GROUP_COLUMNS, FULL_WIDTH, keep_columns,
)
from .sirer_parameter_sensitivity import (
    ANCHOR_PARAMS, AXES, PLOT_METRICS, METRIC_KS, METRIC_NAMES,
    atomic_json, read_json, contract_digest, validate_metrics, exclusive_run_lock,
)

VERSION = "rank256-sirer-experiments-v1"
ANCHOR_ID = "anchor"
EXPERIMENTS = ("main", "ablation", "sensitivity", "all")


@dataclass(frozen=True)
class Setting:
    setting_id: str
    axis: str
    value: float | int | None
    params: dict
    removed_columns: tuple[int, ...] = ()

    @property
    def columns(self):
        return keep_columns(self.removed_columns)

    @property
    def input_width(self):
        return len(self.columns)

    def record(self):
        record = asdict(self)
        record["removed_columns"] = list(self.removed_columns)
        record["input_width"] = self.input_width
        record["feature_names"] = [FEATURE_NAMES[i] for i in self.columns]
        return record


def setting_for(axis, value):
    return ANCHOR_ID if value == ANCHOR_PARAMS[axis] else f"{axis}_{value:g}"


def settings_grid(experiment="main"):
    if experiment not in EXPERIMENTS:
        raise ValueError(f"unknown experiment: {experiment}")
    settings = [Setting(ANCHOR_ID, "anchor", None, dict(ANCHOR_PARAMS))]
    if experiment in ("ablation", "all"):
        settings.extend(Setting("minus_" + group, "ablation", None, dict(ANCHOR_PARAMS), columns)
                        for group, columns in GROUP_COLUMNS.items())
    if experiment in ("sensitivity", "all"):
        for axis, values in AXES.items():
            for value in values:
                if value != ANCHOR_PARAMS[axis]:
                    settings.append(Setting(setting_for(axis, value), axis, value,
                                            {**ANCHOR_PARAMS, axis: value}))
    return tuple(settings)


def effective_params(setting, smoke):
    return {**setting.params, **({"max_iter": 2} if smoke else {})}


def array_sha256(array):
    import numpy as np
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256(f"{value.dtype}:{value.shape}".encode())
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def calibration_features(batch, projector, statements):
    """Keep the anchor's PCA transform batch identical in all experiment modes.

    The first four blocks are positive, uniform, same-disease 1 and 2. Extra
    sampling blocks are projected separately, so adding r=3/4 probes cannot
    change the floating-point projection of the anchor's calibration rows.
    """
    import numpy as np
    from .rank256_sirer import sirer_input
    n_positive = int(np.sum(batch.labels == 1))
    anchor_end = 4 * n_positive
    if n_positive < 1 or len(batch.labels) < anchor_end:
        raise ValueError("the shared batch must contain the anchor's sampling blocks")
    chunks = []
    for begin, end in ((0, anchor_end), (anchor_end, len(batch.labels))):
        if begin == end:
            continue
        _, features = sirer_input(
            batch.features[begin:end],
            projector.transform(batch.gene_ids[begin:end], batch.disease_ids[begin:end]),
            statements.lookup(batch.gene_ids[begin:end], batch.disease_ids[begin:end]),
        )
        chunks.append(features)
    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)


def fit_setting(features, batch, setting, fold_seed, smoke):
    import numpy as np
    from .experiments import SAMPLE_POSITIVE, SAMPLE_UNIFORM, SAMPLE_SAME_DISEASE
    from .fusion import _base_models, balance_train_indices
    if features.ndim != 2 or features.shape[1] != FULL_WIDTH:
        raise ValueError("current full-model input must be 30 columns")
    params = effective_params(setting, smoke)
    repeats = int(params.pop("same_disease_repeats"))
    if set(batch.sample_types.tolist()) - {SAMPLE_POSITIVE, SAMPLE_UNIFORM, SAMPLE_SAME_DISEASE}:
        raise ValueError("unexpected sampling block")
    rows_keep = (batch.sample_types != SAMPLE_SAME_DISEASE) | (batch.repeat_ids <= repeats)
    x = np.ascontiguousarray(features[rows_keep][:, setting.columns], dtype=np.float32)
    y = np.asarray(batch.labels[rows_keep], dtype=np.int8)
    positives = int(np.sum(y == 1))
    unknowns = int(np.sum(y == 0))
    if not np.isfinite(x).all() or positives < 1 or unknowns != positives * (1 + repeats):
        raise ValueError("non-finite input or unexpected sampling counts")
    seed = int(fold_seed) + 3001
    rows = balance_train_indices(np.arange(len(y), dtype=np.int64), y, seed + 97)
    model = _base_models(seed, fast=True)["histogram_boosting"]
    model.set_params(**params, early_stopping=False)
    model.fit(x[rows], y[rows])
    return model, {
        "setting": setting.record(), "model_version": MODEL_VERSION,
        "effective_params": effective_params(setting, smoke),
        "model_seed": seed, "balance_seed": seed + 97,
        "input_width": x.shape[1], "positive_rows": positives,
        "uniform_unknown_rows": positives, "same_disease_unknown_rows": positives * repeats,
        "unknown_rows": unknowns, "balanced_rows": len(rows), "early_stopping": False,
        "training_features_sha256": array_sha256(x), "labels_sha256": array_sha256(y),
        "balanced_row_indices_sha256": array_sha256(rows),
        "calibration_pair_ids_sha256": array_sha256(batch.pair_ids[rows_keep]),
    }


def validate_report(report, digest, fold):
    if report.get("contract_sha256") != digest or report.get("fold") != fold:
        raise ValueError(f"fold {fold}: result contract mismatch")
    if report.get("version") != VERSION or report.get("status") != "complete":
        raise ValueError(f"fold {fold}: incomplete or incompatible result")
    if report.get("model_version") != MODEL_VERSION or report.get("evaluated_diseases", 0) <= 0:
        raise ValueError("incompatible model or empty evaluation")
    grid = settings_grid(report["experiment"])
    if set(report.get("settings", {})) != {s.setting_id for s in grid}:
        raise ValueError("incomplete experiment configuration set")
    for setting in grid:
        block = report["settings"][setting.setting_id]
        if block.get("setting") != setting.record():
            raise ValueError("altered parameter or feature record")
        validate_metrics(block["macro"])
        for section in ("with_statement_macro", "no_statement_macro"):
            if block.get(section):
                validate_metrics(block[section])


def summarize(reports, manifest):
    import numpy as np
    reports = sorted(reports, key=lambda r: r["fold"])
    experiment = manifest["contract"]["experiment"]
    rows = []
    for setting in settings_grid(experiment):
        if not reports:
            break
        metrics = {}
        for metric in METRIC_NAMES:
            values = np.asarray([r["settings"][setting.setting_id]["macro"][metric] for r in reports])
            anchors = np.asarray([r["settings"][ANCHOR_ID]["macro"][metric] for r in reports])
            delta = values - anchors
            metrics[metric] = {
                "mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "fold_values": values.tolist(), "delta_vs_anchor_mean": float(delta.mean()),
                "delta_vs_anchor_std": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                "paired_delta_values": delta.tolist(),
            }
        rows.append({**setting.record(), "folds": len(reports), "metrics": metrics})
    return {
        "version": VERSION, "model": "HGB-LORE-GDA", "model_version": MODEL_VERSION,
        "contract_sha256": manifest["contract_sha256"], "experiment": experiment,
        "experiment_kind": "smoke_only" if manifest["contract"]["smoke"] else experiment,
        "status": "complete" if len(reports) == manifest["folds_requested"] else "partial",
        "folds_requested": manifest["folds_requested"], "folds_completed": len(reports),
        "completed_fold_ids": [r["fold"] for r in reports],
        "settings_completed": len(reports) * len(settings_grid(experiment)),
        "settings_per_fold": len(settings_grid(experiment)), "std_ddof": 1,
        "axes": {axis: list(values) for axis, values in AXES.items()},
        "anchor_params": ANCHOR_PARAMS, "plot_metrics": list(PLOT_METRICS),
        "selection_policy": "Rank256 input fixed by user; sensitivity scores do not retune the anchor.",
        "summary": rows, "fold_reports": reports,
    }
