"""Recover the fitted sklearn randomized-PCA array layout without refitting.

sklearn 1.7.2 tall-input randomized SVD keeps the first k rows of an
oversampled Fortran Vt. Joblib stores its logical values as a contiguous
array, losing the original leading dimension. That changes BLAS dispatch and
can alter float32 projections despite identical PCA parameter hashes.
"""
from __future__ import annotations

import numpy as np


def restore_fitted_components_layout(pca):
    component = np.asarray(pca.components_)
    if component.ndim != 2 or not np.isfinite(component).all():
        raise ValueError("Invalid frozen PCA components")
    k, width = component.shape
    solver = getattr(pca, "_fit_svd_solver", pca.svd_solver)
    n_samples = getattr(pca, "n_samples_", None)
    if (solver != "randomized" or n_samples is None or n_samples < width
            or not 1 <= k <= width or not isinstance(pca.n_oversamples, int)
            or pca.n_oversamples < 1):
        raise ValueError("Unsupported original PCA layout; require the archived tall-input randomized solver")
    # The shape/strides follow the archived solver, not a search over metrics
    # or over numerically convenient alternative PCA parameters.
    leading = min(k + pca.n_oversamples, n_samples, width)
    backing = np.zeros((leading, width), dtype=component.dtype, order="F")
    restored = backing[:k, :]
    restored[:] = component
    if not np.array_equal(component, restored):
        raise ValueError("Restoring PCA strides changed frozen parameter values")
    description = dict(policy="sklearn_1.7.2_tall_randomized_Vt_row_view",
        loaded_strides=list(component.strides), restored_strides=list(restored.strides),
        oversampled_rows=int(leading), shape=list(component.shape), dtype=str(component.dtype),
        parameter_values_unchanged=True, PCA_refitted=False)
    pca.components_ = restored
    return description
