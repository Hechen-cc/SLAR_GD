"""Render the six-metric paper from audited, saved results only.

No training, inference, query-level evaluation, or bootstrap is performed.
Baseline metric run origins remain explicit in the source records and methods.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/pdf/20261103_six_metrics'
AUDIT = ROOT / 'output/analysis/20261103_six_metric_paper'
METRICS = ['AP', 'NDCG@10', 'MRR', 'P@1', 'R@10', 'HR@10']
METHODS = [('rwrh', 'RWRH'), ('rwr_ppi', 'RWR-PPI'), ('hergepred', 'HerGePred'),
           ('modulepred', 'ModulePred'), ('cp_n3', 'CP-N3'), ('tucker_adam', 'TuckER'),
           ('kdgene', 'KDGene'), ('simkgc', 'SimKGC'), ('HGB-LORE-GDA', 'SLAR_GD'),
           ('optimized_gae', 'Optimized-GAE'), ('blant_predict', 'BLANT-Predict')]
RECENT_SUMMARIES = {
    'optimized_gae': 'results/recent_baselines/optimized_gae_v1/74efea1ff0f1c547c3a3/summary.json',
    'blant_predict': 'results/recent_baselines/blant_predict_k4_v1/ae44347e9725f49e7415/summary.json',
}
COMBINATIONS = ['structure_only', 'literature_only', 'statement_only', 'structure_literature',
                'structure_statement', 'literature_statement', 'anchor']
COMPONENTS = ['anchor', 'minus_directional_propagation', 'minus_matrix_completion',
              'minus_weighted_path', 'minus_pmid_statistics', 'minus_semantic_composition']
SOURCES = {}
VALUES = []
CHECKS = []


def read(relative):
    p = ROOT / relative
    SOURCES[relative] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text(encoding='utf-8-sig'))


def load_data():
    verified = read('output/analysis/20261103_completed_ndcg_audit/verified_results.json')
    assert verified['status'] == 'verified_complete'
    baseline = {}
    for key, name in METHODS:
        if key in RECENT_SUMMARIES:
            recent = read(RECENT_SUMMARIES[key])
            assert recent['status'] == 'complete'
            assert recent['completed_fold_numbers'] == list(range(1, 11))
            baseline[key] = {'name': name, 'source': RECENT_SUMMARIES[key],
                             'metrics': {m: dict(recent['summary'][m]) for m in METRICS}}
            continue
        old = verified['legacy_metrics_preserved_as_archived'][key]
        nd = verified['baseline_and_primary_ndcg'][key]
        baseline[key] = {'name': name, 'legacy_source': old['source'],
                         'ndcg_source': nd.get('source_archive', nd.get('source_directory')),
                         'ndcg_run_kind': nd['run_kind'],
                         'metrics': {m: dict(nd['ndcg'] if m == 'NDCG@10' else old['metrics'][m])
                                     for m in METRICS}}
    ablation = {}
    for key, old in verified['ablation_all_metrics'].items():
        ablation[key] = {m: dict(verified['ablation_ndcg'][key] if m == 'NDCG@10' else old[m])
                         for m in METRICS}
    sens = read('results/rank256_sensitivity/rank256_sensitivity/summary.json')
    assert sens['folds_completed'] == 10 and sens['status'] == 'complete'
    sensitivity = []
    for row in sens['summary']:
        item = {k: row[k] for k in ['setting_id', 'axis', 'params']}
        item['metrics'] = {m: dict(verified['sensitivity_ndcg'][row['setting_id']]
                                  if m == 'NDCG@10' else row['metrics'][m]) for m in METRICS}
        sensitivity.append(item)
    sparse = read('results/rank256_sparsity_study/summary.json')
    assert sparse['folds_completed'] == 10 and sparse['status'] == 'complete'
    sparse_nd = verified['postprocess']['sparsity']['summaries']
    sparsity = []
    for row in sparse['summary']:
        if row['section'] != 'all':
            continue
        cond = f"retain_{int(row['retention']*100):03}"
        nd = next(v for v in sparse_nd if (v['condition'], v['setting'], v['section']) ==
                  (cond, row['setting'], 'all'))
        sparsity.append({'retention': row['retention'], 'setting': row['setting'],
                         'metrics': {m: dict(nd if m == 'NDCG@10' else row['metrics'][m])
                                     for m in METRICS}})
    return {'baseline': baseline, 'ablation': ablation, 'sensitivity': sensitivity,
            'sparsity': sparsity, 'metric_order': METRICS,
            'baseline_policy': 'Unified six-metric presentation; metric-specific run provenance retained in methods and source records, without claiming identical predictions across runs.'}


def record(figure, metric, condition, setting, value):
    VALUES.append({'figure': figure, 'metric': metric, 'condition': condition,
                   'setting': setting, 'value': float(value)})


def style(ax, letter=None):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#DADFE4', lw=.5, ls=':')
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=.6)
    if letter:
        ax.text(-.04, 1.045, f'({letter})', transform=ax.transAxes, fontsize=11, fontweight='bold')


def save(fig, name):
    assert not any(type(c).__name__ == 'ErrorbarContainer' for ax in fig.axes for c in ax.containers)
    CHECKS.append({'figure': name, 'error_bars': False, 'axes': len(fig.axes)})
    for ext in ['pdf', 'svg', 'png']:
        p = OUT / f'{name}.{ext}'
        fig.savefig(p, dpi=320, facecolor='white')
        if ext == 'pdf':
            shutil.copy2(p, ROOT / 'manuscript/figures' / p.name)
    plt.close(fig)


def baseline_figure(data):
    fig = plt.figure(figsize=(8.2, 6.2))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, .98], left=.075, right=.99,
                          top=.935, bottom=.075, wspace=.34, hspace=.47)
    colors = ['#7C6B94', '#7C91AE', '#579398', '#B77E69', '#7C91AE', '#819C82']
    for i, (metric, color) in enumerate(zip(METRICS, colors)):
        ax = fig.add_subplot(gs[i//2, i%2])
        vals = [data['baseline'][k]['metrics'][metric]['mean'] for k, _ in METHODS]
        bars = ax.bar(range(len(METHODS)), vals, width=.46, color=color, lw=0)
        assert [b.get_height() for b in bars] == vals
        ax.set_xticks(range(len(METHODS)), [chr(65+j) for j in range(len(METHODS))])
        ax.set_ylabel('Macro AP' if metric == 'AP' else metric)
        ax.set_ylim(0, np.ceil(max(vals)*1.10/.05)*.05)
        style(ax, chr(97+i))
        for (key, _), v in zip(METHODS, vals):
            record('baseline', metric, 'supplementary' if metric == 'NDCG@10' else 'legacy', key, v)
    ax = fig.add_subplot(gs[:, 2]); ax.set_axis_off()
    ax.add_patch(Rectangle((.015, .12), .97, .79, fill=False, lw=.8, ls=(0, (4, 3)), transform=ax.transAxes))
    for j, y in enumerate(np.linspace(.85, .22, len(METHODS))):
        ax.text(.055, y, f'{chr(65+j)}: {METHODS[j][1]}' + (' (Ours)' if METHODS[j][0] == 'HGB-LORE-GDA' else ''),
                transform=ax.transAxes, fontsize=9.1, va='center')
    save(fig, 'baseline_rank256_six_metrics')


def legacy_information_figure(data):
    keys = COMBINATIONS
    labels = ['S', 'L', 'A', 'S + L', 'S + A', 'L + A', 'S + L + A']
    colors = ['#8793A5']*3 + ['#689D98']*3 + ['#B77E69']
    # One row per primary metric: all seven combinations beside an enlarged
    # view of the four combinations containing structure. No metric is omitted.
    fig, axs = plt.subplots(6, 2, figsize=(8.0, 10.1), gridspec_kw={'width_ratios': [1., 1.28]})
    fig.subplots_adjust(left=.10, right=.955, bottom=.055, top=.955, wspace=.48, hspace=1.10)
    for row, metric in enumerate(METRICS):
        values = [data['ablation'][k][metric]['mean'] for k in keys]
        for col, indices in enumerate([list(range(7)), [0, 3, 4, 6]]):
            ax = axs[row, col]
            for y, index in enumerate(indices):
                value = values[index]
                ax.scatter(value, y, s=52 if index == 6 else 37,
                           marker='D' if index == 6 else 'o', color=colors[index],
                           edgecolor='white', linewidth=.65, zorder=3)
                ax.annotate(f'{value:.6f}', (value, y), xytext=(7, 0), textcoords='offset points',
                            ha='left', va='center', fontsize=8., fontweight='bold' if index == 6 else 'normal')
            ax.set_yticks(range(len(indices)), [labels[j] for j in indices])
            ax.set_ylim(len(indices)-.4, -.6)
            if col == 0:
                ax.set_xlim(0, max(values)*1.34)
                ax.set_title('All seven combinations', fontsize=10, pad=10)
            else:
                low = min(values[j] for j in indices); high = max(values[j] for j in indices); span = high-low
                ax.set_xlim(low-span*.13, high+span*.56)
                ax.set_title('With structure: enlarged scale\n' + f'Full - (S + L) = {values[-1]-values[3]:+.6f}', fontsize=9.6, pad=10)
                ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            ax.set_xlabel('Macro AP' if metric == 'AP' else metric, labelpad=3)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.grid(axis='x', color='#DADFE4', lw=.5, ls=':'); ax.set_axisbelow(True)
            ax.tick_params(axis='x', length=2.5, width=.6, labelsize=8)
            ax.tick_params(axis='y', length=0, pad=5, labelsize=8.5)
            ax.text(-.14, 1.20, f'({chr(97+row*2+col)})', transform=ax.transAxes, fontsize=11, fontweight='bold')
        for k, v in zip(keys, values): record('information_ablation', metric, 'all', k, v)
    save(fig, 'information_ablation_rank256')


def legacy_sensitivity_figure(data):
    fig, axs = plt.subplots(2, 3, figsize=(7.7, 4.9))
    fig.subplots_adjust(left=.075, right=.99, bottom=.12, top=.93, wspace=.35, hspace=.48)
    configs = [('learning_rate', 'Learning rate', .05),
               ('same_disease_repeats', 'Same-disease unknowns', 2),
               ('l2_regularization', r'$L_2$ coefficient', .5)]
    for row, metric in enumerate(['AP', 'NDCG@10']):
        for col, (key, label, default) in enumerate(configs):
            ax = axs[row, col]
            points = {r['params'][key]: r['metrics'][metric]['mean'] for r in data['sensitivity'] if r['axis'] in [key, 'anchor']}
            x = sorted(points); vals = [points[v] for v in x]
            bars = ax.bar(range(len(x)), vals, width=.53, color=['#B77E69' if v == default else '#689D98' for v in x])
            assert [b.get_height() for b in bars] == vals
            ax.set_xticks(range(len(x)), [f'{v:g}' for v in x]); ax.set_xlabel(label)
            ax.set_ylabel('Macro AP' if metric == 'AP' else metric); ax.set_ylim(0, .56 if row else .51)
            style(ax, chr(97+row*3+col))
            for j, v in enumerate(vals):
                ax.text(j, v+.009, f'{v:.4f}', ha='center', va='bottom', rotation=90, fontsize=7.1)
                record('sensitivity', metric, key, x[j], v)
    save(fig, 'sensitivity_rank256')


def information_figure(data):
    from plot_information_combinations import main as draw_bar
    with plt.rc_context():
        draw_bar(output_dir=OUT,audit_dir=AUDIT/'information_bar')
    shutil.copy2(OUT/'information_combination_grouped_bar.pdf',
                 ROOT/'manuscript/figures/information_combination_grouped_bar.pdf')
    for key in COMBINATIONS:
        for metric in METRICS:
            record('information_ablation',metric,'all',key,data['ablation'][key][metric]['mean'])
    CHECKS.append({'figure':'information_combination_grouped_bar','error_bars':False,'axes':1,'bars':42})


def sensitivity_figure(data):
    from build_sensitivity_melgene_lines import main as draw_lines, METRICS as selected_metrics, PARAMETERS
    with plt.rc_context():
        draw_lines(data=data,output_dir=OUT,audit_dir=AUDIT/'sensitivity_lines')
    shutil.copy2(OUT/'sensitivity_rank256_melgene_lines.pdf',
                 ROOT/'manuscript/figures/sensitivity_rank256_melgene_lines.pdf')
    for param,_ in PARAMETERS:
        for row in sorted([v for v in data['sensitivity'] if v['axis'] in [param,'anchor']],
                          key=lambda v:v['params'][param]):
            for metric in selected_metrics:
                record('sensitivity',metric,param,row['params'][param],row['metrics'][metric]['mean'])
    CHECKS.append({'figure':'sensitivity_rank256_melgene_lines','error_bars':False,'axes':12,'points':60})


def sparsity_figure(data):
    from build_reference_style_figures import draw_association_sparsity
    pmap = {(r['retention'], r['setting']): r for r in data['sparsity']}
    draw_association_sparsity(pmap, save, record, metrics=METRICS)




def main():
    import argparse
    global OUT, AUDIT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', choices=['all', 'information', 'baseline', 'sensitivity'], default='all')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--audit-dir', type=Path, default=AUDIT)
    args = parser.parse_args()
    OUT = args.output_dir; AUDIT = args.audit_dir
    OUT.mkdir(parents=True, exist_ok=True); AUDIT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 9.5, 'axes.labelsize': 10,
                         'axes.linewidth': .65, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    data = load_data()
    selected = {'information': [information_figure], 'baseline': [baseline_figure], 'sensitivity': [sensitivity_figure]}.get(
        args.figure, [baseline_figure, information_figure, sensitivity_figure, sparsity_figure])
    for fn in selected:
        fn(data)
    (AUDIT/'presentation_data.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with (AUDIT/'figure_values.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(VALUES[0])); writer.writeheader(); writer.writerows(VALUES)
    (AUDIT/'figure_checks.json').write_text(json.dumps({'checks': CHECKS, 'sources_sha256': SOURCES,
                           'training': False, 'inference': False, 'query_evaluation': False}, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f'{len(selected)} updated figures; {len(VALUES)} saved values; no training/inference/evaluation.')


if __name__ == '__main__':
    main()
