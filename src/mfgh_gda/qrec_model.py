"""Balanced histogram-boosting helper used by the current export model."""
import numpy as np
from .fusion import _base_models, balance_train_indices

def _fit_hgb(features: np.ndarray, labels: np.ndarray, index: np.ndarray, seed: int):
    model = _base_models(seed, fast=True)["histogram_boosting"]
    model.set_params(early_stopping=False)
    rows = balance_train_indices(index, labels, seed + 97)
    model.fit(features[rows], labels[rows])
    return model
