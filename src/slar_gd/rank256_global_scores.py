"""Disk-backed, checkpoint-aligned candidate scores for exact global metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .ranking import global_candidate_metrics
from .rank256_layered_ablation import (
    atomic_json, read_json, validate_global_metrics,
)


class GlobalScoreCache:
    """One int8 label vector plus one float32 score vector per branch.

    A disease checkpoint is committed only after flush(). On resume, scores
    beyond the committed row count are overwritten. Arrays are never rounded
    or binned: metrics use the same float32 predictions as disease rankings.
    """

    def __init__(self, directory, total_rows, setting_ids, completed_rows=0):
        self.directory = Path(directory)
        self.total_rows = int(total_rows)
        self.setting_ids = tuple(setting_ids)
        self.arrays = {}
        if (self.total_rows < 1 or not 0 <= completed_rows <= self.total_rows
                or not self.setting_ids or len(set(self.setting_ids)) != len(self.setting_ids)
                or any(not name.replace("_", "").isalnum() for name in self.setting_ids)):
            raise ValueError("invalid global score cache dimensions or setting ids")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.paths = {"labels": self.directory / "labels.npy", **{
            name: self.directory / f"scores_{name}.npy" for name in self.setting_ids
        }}
        try:
            for name, path in self.paths.items():
                dtype = np.dtype("int8" if name == "labels" else "float32")
                if completed_rows:
                    if not path.is_file():
                        raise ValueError(f"committed global scores are missing: {path}")
                    array = np.load(path, mmap_mode="r+", allow_pickle=False)
                    self.arrays[name] = array
                    if array.shape != (self.total_rows,) or array.dtype != dtype:
                        raise ValueError(f"global score cache layout differs: {path}")
                else:
                    self.arrays[name] = np.lib.format.open_memmap(
                        path, mode="w+", dtype=dtype, shape=(self.total_rows,),
                    )
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def write(self, name, begin, values):
        values = np.asarray(values)
        end = begin + len(values)
        if (values.ndim != 1 or not 0 <= begin < end <= self.total_rows
                or not np.isfinite(values).all()):
            raise ValueError("invalid candidate score cache write")
        if name == "labels":
            if not np.isin(values, (0, 1)).all():
                raise ValueError("candidate labels must be binary")
        elif name not in self.setting_ids or np.any((values < 0) | (values > 1)):
            raise ValueError("candidate probabilities must be in [0, 1]")
        self.arrays[name][begin:end] = values

    def flush(self):
        for array in self.arrays.values():
            array.flush()

    def metrics(self, completed_rows, contract_sha256, progress_path, progress=None):
        """Resume sequential global reductions without retaining all branches in RAM."""
        if completed_rows != self.total_rows:
            raise ValueError("global metrics require all candidate scores")
        self.flush()
        progress_path = Path(progress_path)
        expected = {"contract_sha256": contract_sha256, "candidate_pairs": self.total_rows}
        saved = {**expected, "settings": {}}
        if progress_path.exists():
            saved = read_json(progress_path)
            if any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError("global metric checkpoint contract mismatch")
            if not isinstance(saved.get("settings"), dict) or set(saved["settings"]) - set(self.setting_ids):
                raise ValueError("unexpected global metric checkpoint settings")
            for metrics in saved["settings"].values():
                validate_global_metrics(metrics)
        for name in self.setting_ids:
            if name not in saved["settings"]:
                if progress:
                    progress(f"computing_global_metrics setting={name}")
                metrics = global_candidate_metrics(self.arrays["labels"], self.arrays[name])
                validate_global_metrics(metrics)
                saved["settings"][name] = metrics
                atomic_json(progress_path, saved)
        return saved["settings"]

    def close(self):
        for array in self.arrays.values():
            array._mmap.close()
        self.arrays.clear()

    def remove(self):
        """Remove only the explicitly named cache files after the report is saved."""
        self.close()
        for path in self.paths.values():
            path.unlink(missing_ok=True)
        if not any(self.directory.iterdir()):
            self.directory.rmdir()
