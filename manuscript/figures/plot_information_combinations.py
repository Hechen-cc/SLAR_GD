"""Single-axis grouped bars: seven combinations and six raw metrics.

Saved tenfold means only; no error bars, inference, or manuscript replacement.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np

METRICS = ['AP', 'NDCG@10', 'MRR', 'P@1', 'R@10', 'HR@10']
CONFIGS = [
    ('structure_only', 'Structure (S)', '#7C8FA6', 'o', '--'),
    ('literature_only', 'Literature semantics (L)', '#9B8ABB', 's', '--'),
    ('statement_only', 'Statement attributes (A)', '#C6A358', '^', '--'),
    ('structure_literature', 'S + L', '#438BC1', 'o', '-'),
    ('structure_statement', 'S + A', '#55A392', 's', '-'),
    ('literature_statement', 'L + A', '#C18FA4', 'D', '-'),
    ('anchor', 'Full model (S + L + A)', '#CE6D58', 'D', '-'),
]

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'output/analysis/20261103_completed_ndcg_audit/verified_results.json'
OUT = ROOT/'output/pdf/publication_information_combinations'
AUDIT = ROOT/'output/analysis/publication_information_combinations'
LABELS = ['S', 'L', 'A', 'S + L', 'S + A', 'L + A', 'S + L + A (Full)']


def main(output_dir=None,audit_dir=None):
    out=Path(output_dir) if output_dir is not None else OUT
    audit=Path(audit_dir) if audit_dir is not None else AUDIT
    out.mkdir(parents=True, exist_ok=True); audit.mkdir(parents=True, exist_ok=True)
    source = json.loads(SOURCE.read_text(encoding='utf-8-sig'))
    assert source['status'] == 'verified_complete'
    plt.rcParams.update({'font.family':'Arial','font.size':10.5,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax = plt.subplots(figsize=(11.7,5.25),facecolor='white')
    fig.subplots_adjust(left=.075,right=.988,bottom=.125,top=.79)
    x=np.arange(6);width=.105;records=[];bar_checks=[]
    for i,(key,label,color,marker,linestyle) in enumerate(CONFIGS):
        values=[source['ablation_ndcg'][key]['mean'] if m=='NDCG@10'
                else source['ablation_all_metrics'][key][m]['mean'] for m in METRICS]
        shown=np.array(values)*100
        bars=ax.bar(x+(i-3)*width,shown,width=width*.92,color=color,
                    edgecolor='white',linewidth=.55,label=LABELS[i],zorder=3)
        assert np.array_equal(np.array([b.get_height() for b in bars]),shown)
        bar_checks.append({'configuration':key,'source_values':values,
                           'bar_heights':list(map(float,shown)),'matches_source':True})
        for m,value,bar in zip(METRICS,values,bars):
            records.append({'configuration':key,'metric':m,'raw_tenfold_mean':value,
                            'bar_height_percent':float(bar.get_height())})
            if key=='anchor':
                ax.annotate(f'{100*value:.2f}',(bar.get_x()+bar.get_width()/2,bar.get_height()),
                            xytext=(0,4),textcoords='offset points',ha='center',va='bottom',
                            fontsize=10.1,fontweight='semibold',color='#9C503E',clip_on=False)
    ax.set_xlim(-.62,5.66);ax.set_ylim(0,80)
    ax.set_xticks(x,METRICS);ax.tick_params(axis='x',length=0,pad=10,
                                        labelsize=11.2,labelcolor='#263B4C')
    ax.set_ylabel('Ten-fold mean performance (%)',fontsize=11.3,labelpad=10,color='#344B5D')
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.tick_params(axis='y',length=3,width=.6,color='#B2BECA',labelcolor='#607486',labelsize=9.5)
    ax.spines[['top','right']].set_visible(False)
    for side in ['left','bottom']:
        ax.spines[side].set_color('#A9B6C3');ax.spines[side].set_linewidth(.7)
    ax.grid(axis='y',color='#E4EAF0',linewidth=.65);ax.set_axisbelow(True)
    handles=[Patch(facecolor=c,edgecolor='none',label=lab)
             for (_,_,c,_,_),lab in zip(CONFIGS,LABELS)]
    legend=fig.legend(handles=handles,ncol=7,loc='upper center',bbox_to_anchor=(.53,.955),
                      frameon=False,fontsize=10.7,handlelength=1.25,
                      handleheight=.85,handletextpad=.55,columnspacing=1.7)
    for text in legend.get_texts():
        text.set_color('#4A5E6E')
        if '(Full)' in text.get_text():text.set_color('#A95340');text.set_fontweight('semibold')
    assert len(fig.axes)==1
    assert not any(type(c).__name__=='ErrorbarContainer' for c in ax.containers)
    assert len(ax.patches)==42
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'information_combination_grouped_bar.{ext}',dpi=340,facecolor='white')
    plt.close(fig)
    with (audit/'bar_values.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (audit/'provenance.json').write_text(json.dumps({
        'source':SOURCE.relative_to(ROOT).as_posix(),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'metric_order':METRICS,'configurations':[v[0] for v in CONFIGS],
        'bar_checks':bar_checks,'axes':1,'bars':42,'y_limits_percent':[0,80],
        'normalization':False,'display_conversion':'raw mean multiplied by 100 only',
        'error_bars':False,'inserted_into_manuscript':False,'training':False,'inference':False,
        'new_metrics_computed':False,
    },ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Single grouped bar chart: 42 verified bars, no error bars; paper unchanged.')


if __name__=='__main__':
    main()
