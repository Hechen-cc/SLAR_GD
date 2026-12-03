"""Information combinations and nested component ablations of the rank256 model.

This is a new experiment contract. Historical rank256 ablation/sensitivity
grids, model inputs, fit seeds and archived result identities stay unchanged.
"""

from __future__ import annotations

import math

import numpy as np

from .rank256_experiments import (
    ANCHOR_ID, ANCHOR_PARAMS, METRIC_NAMES, METRIC_KS, Setting,
    array_sha256, calibration_features, effective_params, fit_setting,
    atomic_json, read_json, contract_digest, exclusive_run_lock, validate_metrics,
)
from .rank256_sirer import MODEL_VERSION, FULL_WIDTH, GROUP_COLUMNS


VERSION = "rank256-layered-ablation-v1"
EXPERIMENTS = ("combinations", "components", "all")
GLOBAL_METRIC_NAMES = ("AUC", "AUPR", "positive_prevalence")
SUBGROUPS = ("with_statement_macro", "no_statement_macro")
INFORMATION_COLUMNS = {
    "S": tuple(range(6)),
    "L": tuple(range(6, 23)),
    "A": tuple(range(23, 30)),
}
INFORMATION_COMBINATIONS = (
    ("structure_only", ("S",)),
    ("literature_only", ("L",)),
    ("statement_only", ("A",)),
    ("structure_literature", ("S", "L")),
    ("structure_statement", ("S", "A")),
    ("literature_statement", ("L", "A")),
)
COMPONENT_GROUPS = (
    "directional_propagation", "matrix_completion", "weighted_path",
    "pmid_statistics", "semantic_composition",
)
LABELS = {
    ANCHOR_ID: "完整模型",
    "structure_only": "只有结构",
    "literature_only": "只有文献语义",
    "statement_only": "只有陈述属性",
    "structure_literature": "结构 + 文献语义",
    "structure_statement": "结构 + 陈述属性",
    "literature_statement": "文献语义 + 陈述属性",
    "minus_directional_propagation": "删除方向传播",
    "minus_matrix_completion": "删除矩阵补全",
    "minus_weighted_path": "删除加权三步路径",
    "minus_pmid_statistics": "删除PMID统计",
    "minus_semantic_composition": "删除措辞组成与共存属性",
}
# Each contrast is evaluated within the same fold; signs are target - reference.
CONTRASTS = (
    ("literature_given_structure", "structure_literature", "structure_only"),
    ("statement_given_structure", "structure_statement", "structure_only"),
    ("statement_given_literature", "literature_statement", "literature_only"),
    ("literature_given_statement", "literature_statement", "statement_only"),
    ("statement_given_structure_literature", ANCHOR_ID, "structure_literature"),
    ("literature_given_structure_statement", ANCHOR_ID, "structure_statement"),
    ("structure_given_literature_statement", ANCHOR_ID, "literature_statement"),
)


def settings_grid(experiment="all"):
    if experiment not in EXPERIMENTS:
        raise ValueError(f"unknown layered ablation experiment: {experiment}")
    settings = []
    if experiment in ("combinations", "all"):
        for name, blocks in INFORMATION_COMBINATIONS:
            kept = {i for block in blocks for i in INFORMATION_COLUMNS[block]}
            removed = tuple(i for i in range(FULL_WIDTH) if i not in kept)
            settings.append(Setting(name, "information_combination", None,
                                    dict(ANCHOR_PARAMS), removed))
    # One shared full-model reference, even when both layers are requested.
    settings.append(Setting(ANCHOR_ID, "anchor", None, dict(ANCHOR_PARAMS)))
    if experiment in ("components", "all"):
        settings.extend(
            Setting("minus_" + group, "component_ablation", None,
                    dict(ANCHOR_PARAMS), GROUP_COLUMNS[group])
            for group in COMPONENT_GROUPS
        )
    return tuple(settings)


def design_record(experiment):
    grid = settings_grid(experiment)
    return {
        "information_blocks": {
            "S": "关联结构：方向传播、秩256矩阵补全、加权三步路径",
            "L": "文献语义：LORE PCA16及覆盖标记",
            "A": "显式陈述属性：PMID统计、措辞组成与共存标记",
        },
        "information_columns": {key: list(value) for key, value in INFORMATION_COLUMNS.items()},
        "information_combination_ids": [s.setting_id for s in grid
                                        if s.axis == "information_combination"]
                                       + [ANCHOR_ID],
        "component_ablation_ids": [s.setting_id for s in grid
                                   if s.axis == "component_ablation"],
        "labels_zh": {s.setting_id: LABELS[s.setting_id] for s in grid},
        "all_branches_refitted": True,
        "shared_calibration_rows_labels_sampling_and_balance": True,
        "paired_contrast_direction": "target_minus_reference",
    }


def validate_global_metrics(metrics):
    if not isinstance(metrics, dict) or set(metrics) != set(GLOBAL_METRIC_NAMES):
        raise ValueError("missing or unexpected global candidate metrics")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) or not 0 <= v <= 1 for v in metrics.values()):
        raise ValueError("global candidate metrics are non-finite or out of range")


def validate_report(report, digest, fold):
    if report.get("contract_sha256") != digest or report.get("fold") != fold:
        raise ValueError(f"fold {fold}: result contract mismatch")
    if report.get("version") != VERSION or report.get("status") != "complete":
        raise ValueError(f"fold {fold}: incomplete or incompatible result")
    if report.get("model_version") != MODEL_VERSION:
        raise ValueError("incompatible model version")
    n_diseases = report.get("evaluated_diseases")
    if type(n_diseases) is not int or n_diseases < 1:
        raise ValueError("empty or invalid disease evaluation")
    if type(report.get("candidate_pairs")) is not int or report["candidate_pairs"] < 1:
        raise ValueError("invalid candidate count")
    if report.get("global_metrics_computed") is not True:
        raise ValueError("layered ablation requires global candidate metrics")
    grid = settings_grid(report["experiment"])
    if set(report.get("settings", {})) != {s.setting_id for s in grid}:
        raise ValueError("incomplete experiment configuration set")
    for section in SUBGROUPS:
        count = report.get("subgroup_diseases", {}).get(section)
        if type(count) is not int or not 0 <= count <= n_diseases:
            raise ValueError("invalid statement-subgroup disease count")
    shared_training = None
    for setting in grid:
        block = report["settings"][setting.setting_id]
        if block.get("setting") != setting.record():
            raise ValueError("altered parameter or feature record")
        validate_metrics(block["macro"])
        validate_global_metrics(block.get("global"))
        for section in SUBGROUPS:
            if report["subgroup_diseases"][section]:
                validate_metrics(block.get(section, {}))
            elif block.get(section) != {}:
                raise ValueError("nonempty metrics for an empty statement subgroup")
        history = block.get("training", {})
        expected_seed = report["seed"] + 3001
        if (history.get("setting") != setting.record()
                or history.get("input_width") != setting.input_width
                or history.get("effective_params") != effective_params(setting, report["smoke"])
                or history.get("model_seed") != expected_seed
                or history.get("balance_seed") != expected_seed + 97):
            raise ValueError("incompatible branch training record")
        shared = tuple(history.get(key) for key in (
            "labels_sha256", "balanced_row_indices_sha256", "calibration_pair_ids_sha256",
        ))
        if any(not isinstance(value, str) or len(value) != 64 for value in shared):
            raise ValueError("missing shared training row fingerprints")
        if shared_training is not None and shared_training != shared:
            raise ValueError("ablation branches do not share calibration rows/labels/balance")
        shared_training = shared


def _statistics(values, references):
    values = np.asarray(values, dtype=np.float64)
    delta = values - np.asarray(references, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "fold_values": values.tolist(),
        "delta_vs_anchor_mean": float(delta.mean()),
        "delta_vs_anchor_std": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
        "paired_delta_values": delta.tolist(),
        "increased_folds": int(np.sum(delta > 0)),
        "decreased_folds": int(np.sum(delta < 0)),
        "equal_folds": int(np.sum(delta == 0)),
    }


def _aggregate_section(reports, setting_id, section, metric_names):
    # Empty subgroups carry no estimate; never substitute an artificial zero.
    available = [r for r in reports if r["settings"][setting_id][section]]
    return {
        "fold_ids": [r["fold"] for r in available],
        "metrics": {
            metric: _statistics(
                [r["settings"][setting_id][section][metric] for r in available],
                [r["settings"][ANCHOR_ID][section][metric] for r in available],
            ) for metric in metric_names
        } if available else {},
    }


def summarize(reports, manifest):
    contract = manifest["contract"]
    experiment = contract["experiment"]
    reports = sorted(reports, key=lambda r: r["fold"])
    completed = [r["fold"] for r in reports]
    if (len(set(completed)) != len(completed)
            or any(type(f) is not int or not 1 <= f <= manifest["folds_requested"] for f in completed)):
        raise ValueError("duplicate or out-of-range completed folds")
    for report in reports:
        if report["experiment"] != experiment or report["smoke"] != contract["smoke"]:
            raise ValueError("mixed experiment modes in fold reports")
        validate_report(report, manifest["contract_sha256"], report["fold"])
    grid = settings_grid(experiment)
    rows = []
    for setting in grid if reports else ():
        macro = _aggregate_section(reports, setting.setting_id, "macro", METRIC_NAMES)
        rows.append({
            **setting.record(), "label_zh": LABELS[setting.setting_id],
            "folds": len(reports), "metrics": macro["metrics"],
            "global_metrics": _aggregate_section(
                reports, setting.setting_id, "global", GLOBAL_METRIC_NAMES)["metrics"],
            "subgroup_metrics": {
                section: _aggregate_section(reports, setting.setting_id, section, METRIC_NAMES)
                for section in SUBGROUPS
            },
        })
    sections = (("macro", METRIC_NAMES), ("global", GLOBAL_METRIC_NAMES),
                *((section, METRIC_NAMES) for section in SUBGROUPS))
    contrasts = []
    ids = {s.setting_id for s in grid}
    for name, target, reference in CONTRASTS if reports else ():
        if not {target, reference} <= ids:
            continue
        entry = {"contrast_id": name, "target": target, "reference": reference, "sections": {}}
        for section, metric_names in sections:
            available = [r for r in reports if r["settings"][target][section]
                         and r["settings"][reference][section]]
            entry["sections"][section] = {
                "fold_ids": [r["fold"] for r in available], "metrics": {},
            }
            for metric in metric_names if available else ():
                delta = np.asarray([
                    r["settings"][target][section][metric]
                    - r["settings"][reference][section][metric] for r in available
                ])
                entry["sections"][section]["metrics"][metric] = {
                    "mean": float(delta.mean()),
                    "std": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                    "fold_values": delta.tolist(),
                    "increased_folds": int(np.sum(delta > 0)),
                    "decreased_folds": int(np.sum(delta < 0)),
                    "equal_folds": int(np.sum(delta == 0)),
                }
        contrasts.append(entry)
    return {
        "version": VERSION, "model": "HGB-LORE-GDA", "model_version": MODEL_VERSION,
        "contract_sha256": manifest["contract_sha256"], "experiment": experiment,
        "experiment_kind": "smoke_only" if contract["smoke"] else "layered_ablation",
        "status": "complete" if len(reports) == manifest["folds_requested"] else "partial",
        "publication_ready": not contract["smoke"] and completed == list(range(1, 11)),
        "folds_requested": manifest["folds_requested"], "folds_completed": len(reports),
        "completed_fold_ids": completed, "settings_completed": len(reports) * len(grid),
        "settings_per_fold": len(grid), "std_ddof": 1,
        "macro_metric_names": list(METRIC_NAMES), "metric_ks": list(METRIC_KS),
        "global_metric_names": list(GLOBAL_METRIC_NAMES), "global_metrics_computed": True,
        "global_aupr_definition": "sklearn average_precision_score on all fold candidates",
        "metric_selection": "All existing metrics retained; manuscript selection deferred.",
        "anchor_params": dict(ANCHOR_PARAMS), "design": design_record(experiment),
        "summary": rows, "paired_contrasts": contrasts, "fold_reports": reports,
    }
