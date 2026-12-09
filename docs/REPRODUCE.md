# Model reproduction

Run all commands from the repository root with the complete bundled data already present under `data/`. Python 3.10.11 and requirements.txt match the main-model numerical environment.

## Included input scope

The included input files support main-model training and official ten-fold evaluation, parameter-sensitivity/ablation reruns, and the fixed external-model input cohort. It does not include pretrained weights, full rankings, saved per-query ranks, STRING data or attribution snapshots. The experiment map below identifies original result locations; only compact summaries are included. Regenerate outputs or obtain the corresponding original resources before running analyses that require them.

## Main model and analyses

| Experiment | Entry | Saved results |
|---|---|---|
| Main reference and ablation | run_py/61_run_rank256_layered_ablation.py | results/rank256_layered_ablation_all |
| Parameter sensitivity | run_py/58_run_rank256_sirer.py --experiment sensitivity | results/rank256_sensitivity/rank256_sensitivity |
| Full-data ranking export | run_py/59_export_rank256_sirer.py | results/rank256_final_unknown_rankings |
| Training-association sparsity | run_py/67_run_rank256_sparsity_study.py | results/rank256_sparsity_study |
| Semantic deletion retaining coverage | run_py/81_run_rank256_pca_coverage_control.py | results/rank256_pca_coverage_control |
| Random-seed stability | run_py/84_run_rank256_multiseed.py | results/rank256_multiseed |
| Disease-paired statistics | run_py/83_analyze_rank256_paired_statistics.py | output/analysis/rank256_paired_statistics |
| Attribution | run_py/79_explain_rank256_model.py --mode global; run_py/80_explain_rank256_ranking.py | results/rank256_rank_explanation_layoutfix |
| Cancer candidate extraction | run_py/69_prepare_rank256_melgene_cases.py | results/rank256_melgene_case_study |
| STRING analysis | run_py/70_analyze_rank256_lung_network.py | results/rank256_melgene_case_study/lung_network |

Use --help to inspect each entry. Main-model source and result identifiers retain their original names for compatibility with the frozen artifacts. New runs require new output directories. Stability runs may use --fresh-all-seeds rather than reusing a previous machine's execution contract.

The sensitivity experiment used Python 3.10.13 and requirements/sensitivity.txt. Its own reference AP differs from the main-reference AP and must remain separate. Plotting uses requirements/figures.txt; attribution also uses requirements/explainability.txt.

## External evaluation

The fixed 150-pair, 48-disease cohort is in data/validation/rank256_external_comparison. Main-model results are in results/rank256_external_comparison/rank256. Additional seed scores can be reproduced with the main-model-only entry:

```bash
python -m pip install -r requirements/external_model.txt
python run_py/run_external_model.py --seed 20260926 --threads 4 --output-dir results/reproduction_external_model
```

This preserves the original main-model fitting function, fixed supervised background and cross-fitting design. It does not train comparison methods. The fixed anchor metadata and cohort are supplied; original full anchor predictions and fitted weights are omitted. Use the publication summaries for the reported comparisons, or regenerate model scores.

## Comparison results

results/baselines/<method>/metrics.json provides six metrics and the original metric-source paths for each of the ten methods. Compact long-format fold tables retain the original metric values and their separate evaluation-source labels; full query-level archives are omitted. Earlier AP and NDCG values may have different evaluation origins; their existing provenance is preserved. There is no comparison-method training code, pretrained language model, or baseline model weight in this distribution.

## Figures and cases

The exact paper PDFs are in manuscript/figures. The saved baseline table can be replotted without training comparison methods:

```bash
python manuscript/figures/build_six_metric_figures.py --figure baseline
python manuscript/figures/build_six_metric_figures.py --figure information
python manuscript/figures/build_sensitivity_melgene_lines.py
# Attribution plotting requires regenerated or separately retained attribution snapshots.
```

ShinyGO 0.86.0 case inputs/exports and STRING v12.5 resources remain in the original complete archive, rather than this repository. Case and network analysis require these original resources or an explicitly version-matched reconstruction. COSMIC complete raw files follow the provider's access terms and are not included in the bundled inputs; supplied candidate annotation results remain available.
