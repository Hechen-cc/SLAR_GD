"""Figure 5 uses grouped bars; Figure 7 restores the original grouped AP bars.

Only frozen results are read. No models, inference, or new evaluations.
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
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/pdf/20261101_reference_style'
AUDIT = ROOT / 'output/analysis/20261101_reference_style_figures'
COLORS = ['#C5CFDA', '#91B8D3', '#DCA3B8']
ACCENT = '#94556F'
BRANCHES = [('structure', 'S'), ('structure_lore', 'S + L'), ('full', 'S + L + A')]
RATES = [.25, .5, 1.]


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color('#A2B1C3')
        ax.spines[side].set_linewidth(.65)
    ax.grid(axis='y', color='#E4EAF1', linewidth=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=.6, color='#A2B1C3', labelcolor='#35475D', labelsize=8.5)
    ax.yaxis.set_major_locator(MultipleLocator(10))


def legend(fig, top):
    handles = [Patch(facecolor=color, edgecolor='none', label=label)
               for (_, label), color in zip(BRANCHES, COLORS)]
    fig.legend(handles=handles, ncol=3, frameon=False, loc='upper center',
               bbox_to_anchor=(.54, top), fontsize=9, handlelength=1.25,
               columnspacing=2.0, handletextpad=.5)


def gain_bracket(ax, x0, x1, y, delta):
    """A comparison bracket above means, not an error/uncertainty interval."""
    ax.plot([x0, x0, x1, x1], [y-.7, y, y, y-.7], color=ACCENT,
            linewidth=.75, solid_capstyle='butt', clip_on=False)
    ax.text((x0+x1)/2, y+1.8, f'$\\Delta$ {delta:+.2f} pp', ha='center', va='bottom',
            color=ACCENT, fontsize=7.5,
            bbox={'boxstyle': 'round,pad=.22', 'fc': '#FFF7FA', 'ec': '#EBD6E0', 'lw': .55})


def draw_association_sparsity(pmap, save, record, metrics=None):
    """Show saved means; optional metrics extend the established bar layout."""
    metrics = metrics or ['AP', 'MRR', 'P@1', 'R@10']
    rows = (len(metrics)+1)//2
    fig, axs = plt.subplots(rows, 2, figsize=(7.8, 2.35*rows+.3))
    fig.subplots_adjust(left=.09, right=.985, bottom=.075 if rows == 3 else .11,
                        top=.915 if rows == 3 else .88, wspace=.27, hspace=.43)
    x = np.arange(3); width = .225; audit = []
    for index, (ax, metric) in enumerate(zip(axs.flat, metrics)):
        values = {}
        for j, (branch, label) in enumerate(BRANCHES):
            raw = [pmap[rate, branch]['metrics'][metric]['mean'] for rate in RATES]
            values[branch] = raw
            bars = ax.bar(x+(j-1)*width, np.array(raw)*100, width=width*.92,
                          color=COLORS[j], edgecolor='white', linewidth=.45, zorder=3)
            for bar, rate, value in zip(bars, RATES, raw):
                record('association_sparsity', metric, rate, branch, value)
                if branch == 'full':
                    ax.annotate(f'{100*value:.2f}',
                                (bar.get_x()+bar.get_width()/2, 100*value),
                                xytext=(0, 2), textcoords='offset points', ha='center',
                                va='bottom', fontsize=7.6, color=ACCENT, fontweight='bold')
        for i, rate in enumerate(RATES):
            delta = (values['full'][i]-values['structure'][i])*100
            gain_bracket(ax, x[i]-width, x[i]+width, values['full'][i]*100+8.7, delta)
            audit.append({'metric': metric, 'retention': rate, 'gain_pp': delta})
        ceiling = np.ceil((max(values['full'])*100+12)/10)*10
        ax.set_ylim(0, ceiling); ax.set_xticks(x, ['25', '50', '100'])
        ax.set_xlabel('Retained training associations (%)', fontsize=9)
        ax.set_ylabel(('Macro AP' if metric == 'AP' else metric)+' (%)', fontsize=9.5)
        style(ax)
        ax.text(-.10, 1.025, f'({chr(97+index)})', transform=ax.transAxes,
                fontsize=11, fontweight='bold', color='#26384D')
    legend(fig, .995)
    save(fig, 'association_sparsity_rank256')
    return audit


def draw_degree_strata(strata, save, record):
    """Restore the original three-panel grouped AP bars."""
    with plt.rc_context({'font.family': 'STIXGeneral', 'font.size': 9.5,
                         'axes.labelsize': 10, 'axes.linewidth': .65,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        return _draw_degree_strata(strata, save, record)


def _draw_degree_strata(strata, save, record):
    rates = RATES; groups = np.arange(3); width = .235
    original_colors = ['#8793A5', '#689D98', '#B77E69']
    fig, axs = plt.subplots(1, 3, figsize=(7.7, 2.75))
    fig.subplots_adjust(left=.075, right=.99, bottom=.24, top=.77, wspace=.32)
    cohort_metadata = []
    for i, (ax, group) in enumerate(zip(axs, ['1-5', '6-20', '>20'])):
        counts = set()
        ax.set_gid(f'AP-bars:{group}')
        for j, (branch, label) in enumerate(BRANCHES):
            selected = [next(row for row in strata
                             if row['condition'] == f'retain_{int(rate*100):03}'
                             and row['setting'] == branch and row['section'] == 'all'
                             and row['dimension'] == 'original_training_degree'
                             and row['group'] == group and row['metric'] == 'AP') for rate in rates]
            if any(int(row['represented_folds']) != 10 for row in selected):
                raise ValueError(f'Incomplete saved fold coverage: {group}/{branch}')
            counts.update(int(row['disease_fold_queries']) for row in selected)
            values = [float(row['mean_of_fold_means']) for row in selected]
            ax.bar(groups+(j-1)*width, values, width=width*.91,
                   color=original_colors[j], label=label)
            for rate, value in zip(rates, values):
                record('disease_strata', 'AP', f'{group}/{rate}', branch, value)
        if len(counts) != 1:
            raise ValueError(f'Inconsistent cohort size: {group}')
        cohort_metadata.append({'group': group, 'disease_fold_records': counts.pop()})
        ax.set_xticks(groups, ['25', '50', '100'])
        ax.set_xlabel('Retained associations (%)'); ax.set_ylabel('Macro AP')
        ax.set_title(f'Original degree: {group}', fontsize=9.5); ax.set_ylim(0, .55)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#DADFE4', lw=.5, ls=':'); ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=.6)
        ax.text(-.02, 1.055, f'({chr(97+i)})', transform=ax.transAxes,
                fontsize=11, fontweight='bold')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc='upper center',
               bbox_to_anchor=(.55, 1.0))
    save(fig, 'sparse_disease_strata_rank256')
    return cohort_metadata


def main():
    import argparse
    global OUT, AUDIT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', choices=['5', '7', 'all'], default='all')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--audit-dir', type=Path, default=AUDIT)
    args = parser.parse_args(); OUT = args.output_dir; AUDIT = args.audit_dir
    OUT.mkdir(parents=True, exist_ok=True); AUDIT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 9.5,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': True})
    inputs = [ROOT/'results/rank256_sparsity_study/summary.json',
              ROOT/'output/analysis/rank256_evidence_studies/sparsity/stratified_metrics.csv']
    data = json.loads(inputs[0].read_text(encoding='utf-8'))
    if data['status'] != 'complete' or data['folds_completed'] != 10:
        raise ValueError('Expected complete saved tenfold results.')
    pmap = {(row['retention'], row['setting']): row for row in data['summary'] if row['section'] == 'all'}
    with inputs[1].open(encoding='utf-8-sig', newline='') as stream:
        strata = list(csv.DictReader(stream))
    values = []; bars_checked = []; files = []

    def record(figure, metric, condition, setting, value):
        values.append({'figure': figure, 'metric': metric, 'condition': condition,
                       'setting': setting, 'source_value': value, 'display_height': value*(100 if figure == 'association_sparsity' else 1)})

    def save(fig, name):
        if name == 'association_sparsity_rank256':
            expected = values[-36:]
            actual = [float(bar.get_height()) for ax in fig.axes for container in ax.containers for bar in container]
            if actual != [row['display_height'] for row in expected]:
                raise ValueError(f'Bar values differ from saved means: {name}')
            bars_checked.append({'figure': name, 'bar_count': len(actual), 'source_match': True})
        else:
            expected = values[-27:]
            actual = [float(bar.get_height()) for ax in fig.axes
                      for container in ax.containers for bar in container]
            if actual != [row['source_value'] for row in expected]:
                raise ValueError('Restored AP bars differ from saved means.')
            if len(fig.axes) != 3 or any(ax.lines for ax in fig.axes):
                raise ValueError('Expected only the original three grouped-bar panels.')
            bars_checked.append({'figure': name, 'bar_count': len(actual), 'source_match': True,
                                 'line_points': 0, 'count_bars': 0, 'display_units': 'AP ratio',
                                 'AP_axis_ranges': [list(ax.get_ylim()) for ax in fig.axes],
                                 'restored_original_presentation': True})
        for ext in ['pdf', 'png', 'svg']:
            p = OUT/f'{name}.{ext}'; fig.savefig(p, dpi=300, facecolor='white')
            shutil.copy2(p, ROOT/'output/pdf/rank256_paper_update'/p.name)
        shutil.copy2(OUT/f'{name}.pdf', ROOT/'manuscript/figures'/f'{name}.pdf')
        files.append(name); plt.close(fig)

    gains = draw_association_sparsity(pmap, save, record) if args.figure != '7' else []
    counts = draw_degree_strata(strata, save, record) if args.figure != '5' else []
    payload = {'source_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
               'figures': files, 'display_per_figure': {'association_sparsity_rank256': 'percent', 'sparse_disease_strata_rank256': 'AP ratio'},
               'gain_units': 'percentage points (pp)', 'bar_checks': bars_checked,
               'values': values, 'sparsity_gains': gains, 'strata_counts_and_gains': counts,
               'figure7_display': 'original grouped AP bars; columns are original-degree groups; x is retention rate; no count bars or curves',
               'error_bars': False, 'training': False, 'ndcg_results_used': False}
    (AUDIT/'figure_values.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f'Updated {len(files)} figure(s); {len(values)} original means checked; no training or evaluation.')


if __name__ == '__main__':
    main()
