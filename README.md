# SLAR_GD

**Structure- and Literature-Aware Ranking of Gene–Disease Associations**

SLAR_GD ranks candidate genes by combining association structure, pairwise literature semantics, and explicit statement attributes with histogram-based gradient boosting.

## Contents

| Directory | Contents |
|---|---|
| `src/slar_gd/` | Model, features, ranking, and analysis routines |
| `run_py/` | Experiment and analysis implementations |
| `data/` | Complete input files in their original directory structure |
| `results/` | Published model and analysis summaries; results for ten comparison methods |
| `manuscript/figures/` | Paper figures and plotting scripts |
| `requirements/` | Optional analysis environments |
| `reproducibility/` | Input provenance and checksums |

## Installation and data

Use Python 3.10.11 and run these commands from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python tools/check_release.py --hashes
```

Code and all 20 frozen input files are stored together. The original files are directly available under `data/processed/`, `data/raw/`, and `data/validation/`. No restoration, concatenation, release attachment, or separate dataset download is required. Original input bytes and SHA-256 values are preserved.

The CPU model does not require PyTorch, CUDA, or DGL. Its 30 inputs are six structural features, 16 literature PCA components, one coverage indicator, and seven statement attributes. GO, PPI, and HPO are not final-classifier inputs; auxiliary files read by the shared feature interface are retained.

## Training and prediction

```bash
python train.py --experiment all --folds 10 --seed 20260826 --threads 4 --workers 1 --output-dir results/reproduction_main
python predict.py --seed 20260826 --threads 4 --output-dir results/reproduction_full_rankings
python query.py --ranking-dir results/reproduction_full_rankings --disease C0007120 --top 20
```

The first command reproduces the main reference and its information/component ablations. The archived main-reference AP is 0.442740. Use new output directories when reproducing experiments. Source fingerprints change when package paths change; historical results retain their original source identifiers and metrics.

```bash
python sensitivity.py --experiment sensitivity --folds 10 --seed 20260826 --threads 4 --workers 1 --output-dir results/reproduction_sensitivity
```

See [docs/REPRODUCE.md](docs/REPRODUCE.md) for analysis entry points and the separate sensitivity environment, and [DATA.md](DATA.md) for input origins and resource scope. Paper figures are provided as saved artifacts. Some attribution and case analyses additionally require regenerated outputs or the original versioned third-party resources, as documented there.

## Results and data sources

Only published comparison results are provided for the ten baselines; their training code and weights are excluded. Full candidate-score arrays, model checkpoints, caches, virtual environments, and failed experiments are not included. Original numerical result files are preserved unchanged.

Literature features are derived from LORE (https://doi.org/10.1093/bib/bbaf070), using the public source dataset at https://doi.org/10.5281/zenodo.14607639. Third-party data remain subject to their providers' terms. See [DATA.md](DATA.md).
