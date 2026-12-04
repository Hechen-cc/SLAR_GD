# SLAR_GD

**Structure- and Literature-Aware Ranking of Gene–Disease Associations**

This repository provides the final SLAR_GD implementation, manuscript figures, and experimental results. For the ten comparison methods, it includes evaluation results and their sources; their implementations, training scripts, pretrained models, and weights are not distributed here.

## Repository contents

| Path | Contents |
|---|---|
| `src/mfgh_gda/` | Model implementation, feature construction, ranking, and analysis routines |
| `run_py/` | Entry points for training, prediction, ablation, sensitivity, attribution, case studies, and external evaluation |
| `results/publication/` | Manuscript comparison tables and metric provenance |
| `results/baselines/<method>/metrics.json` | Six ranking metrics and original result-file references for each comparison method |
| `manuscript/figures/` | Manuscript figures and plotting code |
| `requirements/` | Optional dependencies for analysis and visualization |
| `docs/REPRODUCE.md` | Experiment entry points and reproduction instructions |

The final model version is `sirer-rank256-30-v1`. Its 30 input features comprise six association-structure features, 16 literature PCA components, one literature-coverage indicator, and seven explicit statement attributes. GO, PPI, and HPO features are not inputs to the final classifier. Fixed auxiliary views remain available to the shared feature-generation routines.

## Installation

Use Python **3.10.11** in a dedicated environment. From the repository root, run:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

The final model runs on the CPU and does not require PyTorch, CUDA, or DGL. Install the appropriate dependency file from `requirements/` for plotting, attribution, or other analyses.

## Download and restore essential inputs

Download the single release attachment **`slar_gd_essential_inputs.zip`**, then run:

```bash
python tools/restore_assets.py --archive-dir /path/to/downloaded_assets
python -B tools/check_release.py --hashes
```

This archive contains the frozen inputs needed to train and evaluate the final model on the official ten folds, plus the small fixed external-cohort inputs. It excludes pretrained model weights, complete candidate-score arrays, full rankings, and intermediate caches. Their absence does not prevent training the model from scratch.

Compact publication summaries and per-fold comparison metrics are included in the repository. See [DOWNLOAD_DATA.md](DOWNLOAD_DATA.md) for the exact archive scope.

## Reproduce the main experiment

After restoring the data, run the official ten-fold experiment and its information-combination and component ablations:

```bash
python run_py/61_run_rank256_layered_ablation.py --experiment all --folds 10 --seed 20260826 --threads 4 --workers 1 --output-dir results/reproduction_main
```

The archived main experiment achieves a disease-macro-averaged AP of **0.442740**. The sensitivity experiment has its own reference run, which is recorded separately. Use a new `results/reproduction_*` directory for each new experiment to preserve the archived results.

To produce full-data candidate rankings and query them, first run the export:

```bash
python run_py/59_export_rank256_sirer.py --seed 20260826 --threads 4 --output-dir results/reproduction_full_rankings
python run_py/query.py --ranking-dir results/reproduction_full_rankings --disease C0007120 --top 20
```

## Experimental results

The repository retains publication summaries for the main experiment and analyses, manuscript figures, and compact per-fold comparison metrics. Detailed attribution snapshots, original case-resource exports, query-level scores, and model checkpoints remain in the complete local archive and are not part of this minimal upload.

Results for RWRH, RWR-PPI, HerGePred, ModulePred, CP-N3, TuckER, KDGene, SimKGC, Optimized-GAE, and BLANT-Predict are indexed under `results/baselines/`. The six reported ranking metrics are AP, NDCG@10, MRR, P@1, R@10, and HR@10. Original metric provenance is retained, including separate AP and NDCG evaluation sources where applicable.

See [docs/REPRODUCE.md](docs/REPRODUCE.md) for the experiment map, environments, and saved-result locations.
