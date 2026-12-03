"""Content fingerprints and strict fold checkpoints for experiments 25 and 45.

This module does not change feature construction, fitting, or ranking. Old
checkpoints without an input manifest are deliberately not upgraded: their
missing provenance cannot be recovered by hashing today's files.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import platform


RESUME_SCHEMA = "sirer-ablation-content-manifest-v2"
CORE_SOURCE_NAMES = (
    "__init__.py",
    "ablation_checkpoint.py",
    "data.py",
    "splits.py",
    "model.py",
    "directional_hypergraph.py",
    "fusion.py",
    "rank_train.py",
)
PROCESSED_NAMES = (
    "metadata.json", "association.npz", "ppi.npz", "gene_go.npz", "disease_hpo.npz",
)
VIEW_NAMES = (
    "metadata.json", "gene_go_embedding.npy", "disease_hpo_embedding.npy",
    "go_graph.npz", "hpo_graph.npz", "ppi_graph.npz",
    "gene_fused_graph.npz", "disease_fused_graph.npz",
)


def file_sha256(path: Path, *, source: bool = False) -> str:
    """Hash complete contents; normalize line endings only for Python sources."""
    digest = hashlib.sha256()
    if source:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    else:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _manifest_sha256(manifest: dict[str, str]) -> str:
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def run_fingerprints(
    root: Path,
    runner: Path,
    source_files: tuple[Path, ...],
    lookup: Path,
    statement_cache: Path,
) -> dict:
    """Capture sources, actual cached inputs, folds, and numerical package versions."""
    root = root.resolve()
    sources = {path.resolve() for path in source_files}
    sources.add(runner.resolve())
    sources.update(root / "src/mfgh_gda" / name for name in CORE_SOURCE_NAMES)
    source_manifest = {
        path.relative_to(root).as_posix(): file_sha256(path, source=True)
        for path in sorted(sources)
    }
    processed = root / "data/processed/hergepred"
    inputs = {
        "hergepred/" + name: processed / name for name in PROCESSED_NAMES
    }
    inputs.update({
        "biological_views/" + name: processed / "biological_views" / name
        for name in VIEW_NAMES
    })
    inputs.update({
        "official_folds": root / "data/raw/hergepred/dis_gene_cv10.json",
        "lore_lookup": lookup,
        "statement_cache": statement_cache,
    })
    data_manifest = {
        name: file_sha256(path) for name, path in sorted(inputs.items())
    }
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"):
        versions[name] = metadata.version(name)
    return {
        "resume_schema": RESUME_SCHEMA,
        "source_files_sha256": source_manifest,
        "source_sha256": _manifest_sha256(source_manifest),
        "input_files_sha256": data_manifest,
        "input_sha256": _manifest_sha256(data_manifest),
        "statement_cache_sha256": data_manifest["statement_cache"],
        "runtime_versions": versions,
    }


def validate_output(root: Path, output: Path, frozen: tuple[Path, ...]) -> None:
    """Validate destinations before any training or temporary-directory cleanup."""
    try:
        output.relative_to((root / "results").resolve())
    except ValueError as error:
        raise SystemExit("--output must be a JSON file inside the project results directory") from error
    if output.suffix.lower() != ".json" or output.name.lower().endswith(".partial.json"):
        raise SystemExit("--output must name the final .json file, not a .partial.json checkpoint")
    if output in {path.resolve() for path in frozen}:
        raise SystemExit(f"refusing to overwrite frozen result: {output}")


def _differences(saved: dict, current: dict, prefix: str = "") -> list[str]:
    differences = []
    for key in sorted(set(saved) | set(current)):
        name = f"{prefix}.{key}" if prefix else key
        if key not in saved or key not in current:
            differences.append(name)
        elif isinstance(saved[key], dict) and isinstance(current[key], dict):
            differences.extend(_differences(saved[key], current[key], name))
        elif saved[key] != current[key]:
            differences.append(name)
    return differences


def _read_checkpoint(
    path: Path, settings: dict, version: str, model_names: tuple[str, ...]
) -> dict:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot read checkpoint; original file retained: {path}: {error}") from error
    if not isinstance(saved, dict) or saved.get("version") != version:
        raise SystemExit(
            f"checkpoint format/version is incompatible: {path}; "
            "keep the old result and use a different --output"
        )
    saved_settings = saved.get("settings")
    if not isinstance(saved_settings, dict) or saved_settings.get("resume_schema") != RESUME_SCHEMA:
        raise SystemExit(
            f"checkpoint lacks the required code/data fingerprints: {path}; "
            "it cannot be safely resumed; keep it and use a different --output"
        )
    saved_requested = saved_settings.get("folds_requested")
    if type(saved_requested) is not int or not 1 <= saved_requested <= 10:
        raise SystemExit(f"invalid requested fold count in checkpoint: {path}")
    if settings["folds_requested"] < saved_requested:
        raise SystemExit(f"requested fold count may only stay equal or increase: {path}")
    old = dict(saved_settings)
    current = dict(settings)
    # Paths may move while file contents stay identical. All hashes, seeds,
    # branch definitions, thread counts and evaluation options remain checked.
    for key in ("folds_requested", "lore_lookup", "statement_cache"):
        old.pop(key, None)
        current.pop(key, None)
    changed = _differences(old, current)
    if changed:
        details = ", ".join(changed[:20])
        if len(changed) > 20:
            details += f", ... ({len(changed)} differences)"
        raise SystemExit(
            f"checkpoint incompatible; changed: {details}; result={path}. "
            "Original file retained. Restore the matching inputs/code or use a new --output."
        )
    reports = saved.get("fold_reports")
    if (not isinstance(reports, list) or type(saved.get("folds_completed")) is not int
            or saved["folds_completed"] != len(reports)):
        raise SystemExit(f"checkpoint fold count is inconsistent: {path}")
    if len(reports) > saved_requested:
        raise SystemExit(f"checkpoint contains more folds than requested: {path}")
    for index, report in enumerate(reports, start=1):
        if not isinstance(report, dict) or report.get("fold") != index:
            raise SystemExit(f"checkpoint must contain consecutive completed folds from 1: {path}")
        models = report.get("models")
        if not isinstance(models, dict) or set(models) != set(model_names):
            raise SystemExit(f"checkpoint model branches differ at fold {index}: {path}")
        history = report.get("selection_history", {})
        expected_seed = settings["seed"] + index - 1 + settings["shared_model_seed_offset"]
        if not isinstance(history, dict) or history.get("shared_seed") != expected_seed:
            raise SystemExit(f"checkpoint training seed differs at fold {index}: {path}")
        branches = history.get("branches", {})
        if not isinstance(branches, dict) or set(branches) != set(model_names):
            raise SystemExit(f"checkpoint training branches differ at fold {index}: {path}")
        for name in model_names:
            if (not isinstance(branches[name], dict)
                    or branches[name].get("input_width") != settings["branch_widths"][name]):
                raise SystemExit(f"checkpoint input width differs: fold={index} model={name}")
            model = models[name]
            metrics = model.get("macro") if isinstance(model, dict) else None
            if not isinstance(metrics, dict) or "AP" not in metrics:
                raise SystemExit(f"checkpoint lacks disease-macro AP: fold={index} model={name}")
            if any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in metrics.values()):
                raise SystemExit(f"checkpoint contains non-finite macro metrics: fold={index} model={name}")
            global_metrics = model.get("global", {})
            if not isinstance(global_metrics, dict) or any(
                not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in global_metrics.values()
            ):
                raise SystemExit(f"checkpoint contains invalid global metrics: fold={index} model={name}")
            if settings["skip_global"]:
                if global_metrics:
                    raise SystemExit(f"checkpoint global-metric mode differs at fold {index}: {path}")
            elif not {"AUC", "AUPR"} <= set(global_metrics):
                raise SystemExit(f"checkpoint is missing global metrics at fold {index}: {path}")
        for section in ("with_statement_macro", "no_statement_macro"):
            group = report.get(section)
            if not isinstance(group, dict) or set(group) != set(model_names):
                raise SystemExit(f"checkpoint lacks subgroup metrics: fold={index} section={section}")
            for metrics in group.values():
                if not isinstance(metrics, dict) or any(
                    not isinstance(value, (int, float)) or not math.isfinite(value)
                    for value in metrics.values()
                ):
                    raise SystemExit(f"checkpoint has invalid subgroup metrics: fold={index} section={section}")
    elapsed = saved.get("elapsed_seconds", 0.0)
    if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
        raise SystemExit(f"checkpoint elapsed time is invalid: {path}")
    return saved


def load_resume(
    output: Path, settings: dict, *, version: str, model_names: tuple[str, ...]
) -> tuple[list[dict], float]:
    """Read a validated final/partial checkpoint without modifying either file."""
    partial = output.with_suffix(".partial.json")
    final_payload = _read_checkpoint(output, settings, version, model_names) if output.is_file() else None
    partial_payload = _read_checkpoint(partial, settings, version, model_names) if partial.is_file() else None
    if final_payload is not None and partial_payload is not None:
        final_reports = final_payload["fold_reports"]
        partial_reports = partial_payload["fold_reports"]
        if len(partial_reports) < len(final_reports) or partial_reports[:len(final_reports)] != final_reports:
            raise SystemExit(f"final and partial checkpoints disagree; original files retained: {output}")
    saved = partial_payload if partial_payload is not None else final_payload
    if saved is None:
        return [], 0.0
    return saved["fold_reports"], float(saved.get("elapsed_seconds", 0.0))
