# Project structure

Public commands are `train.py`, `predict.py`, `query.py`, `sensitivity.py`, and `external.py`. The importable package is `slar_gd`. Numbered analysis implementations remain in `run_py/` to preserve their dependency relationships and experiment mapping. Existing model/version identifiers in saved results describe the original experiments.

The complete input files are included directly under `data/`. All numerical inputs and saved result files are losslessly preserved. New executions use new source fingerprints and must write to new output directories.
