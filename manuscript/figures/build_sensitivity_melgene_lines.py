"""Three parameter rows by four metric columns, following MELGene Figure 4.

All plotted points are saved, audited tenfold means; no model is executed.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'output/pdf/20261103_bar_ablation_line_sensitivity'
AUDIT = ROOT/'output/analysis/20261103_bar_ablation_line_sensitivity'
METRICS = ['AP', 'NDCG@10', 'R@10', 'HR@10']
PARAMETERS = [('learning_rate','Learning rate'),
              ('same_disease_repeats','Same-disease unknowns'),
              ('l2_regularization',r'$L_2$ regularization')]
COLORS = ['#2E7EB5','#3C98AE','#4A9B64','#93BE6C']
MARKERS = ['o','^','s','D']
LIMITS = [(.355,.455),(.405,.505),(.500,.555),(.665,.710)]
TICKS = [[.36,.38,.40,.42,.44],[.42,.44,.46,.48,.50],
         [.50,.51,.52,.53,.54,.55],[.67,.68,.69,.70,.71]]


def load_rows():
    p=ROOT/'results/rank256_sensitivity/rank256_sensitivity/summary.json'
    q=ROOT/'output/analysis/20261103_completed_ndcg_audit/verified_results.json'
    sens=json.loads(p.read_text(encoding='utf-8-sig'));nd=json.loads(q.read_text(encoding='utf-8-sig'))
    assert sens['status']=='complete' and sens['folds_completed']==10 and nd['status']=='verified_complete'
    rows=[]
    for row in sens['summary']:
        rows.append({'setting_id':row['setting_id'],'axis':row['axis'],'params':row['params'],
                     'metrics':{m:dict(nd['sensitivity_ndcg'][row['setting_id']]
                                       if m=='NDCG@10' else row['metrics'][m]) for m in METRICS}})
    return rows,{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest(),
                 q.relative_to(ROOT).as_posix():hashlib.sha256(q.read_bytes()).hexdigest()}


def main(data=None,output_dir=None,audit_dir=None):
    out=Path(output_dir) if output_dir is not None else OUT
    audit=Path(audit_dir) if audit_dir is not None else AUDIT
    out.mkdir(parents=True,exist_ok=True);audit.mkdir(parents=True,exist_ok=True)
    rows,sources=load_rows() if data is None else (data['sensitivity'],{})
    plt.rcParams.update({'font.family':'Times New Roman','font.size':9,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axs=plt.subplots(3,4,figsize=(8.6,6.0))
    fig.subplots_adjust(left=.065,right=.92,bottom=.080,top=.905,wspace=.29,hspace=.32)
    values=[];line_checks=[]
    for i,(param,label) in enumerate(PARAMETERS):
        points=sorted([r for r in rows if r['axis'] in [param,'anchor']],key=lambda r:r['params'][param])
        assert len(points)==5
        levels=[r['params'][param] for r in points]
        x=np.arange(5)
        for j,metric in enumerate(METRICS):
            ax=axs[i,j];y=np.array([r['metrics'][metric]['mean'] for r in points])
            assert all(LIMITS[j][0]<v<LIMITS[j][1] for v in y)
            line,=ax.plot(x,y,color=COLORS[j],linewidth=1.15,marker=MARKERS[j],
                          markersize=3.1,markeredgewidth=.35,markeredgecolor=COLORS[j])
            assert np.array_equal(line.get_ydata(),y)
            assert not ax.containers
            ax.set_xlim(-.18,4.18);ax.set_xticks(x,[f'{v:g}' for v in levels])
            ax.set_ylim(*LIMITS[j]);ax.set_yticks(TICKS[j]);ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            ax.tick_params(axis='x',length=2,width=.45,pad=2,labelsize=7.5)
            ax.tick_params(axis='y',length=2,width=.45,pad=2,labelsize=7.5)
            ax.grid(color='#D5D8DB',linewidth=.5,alpha=.95);ax.set_axisbelow(True)
            for spine in ax.spines.values():spine.set_color('#8B9298');spine.set_linewidth(.55)
            for point,value in zip(points,y):
                values.append({'parameter':param,'level':point['params'][param],
                               'setting_id':point['setting_id'],'metric':metric,'raw_mean':float(value)})
            line_checks.append({'parameter':param,'metric':metric,'levels':levels,
                                'means':list(map(float,y)),'verified':True})
    # Match the reference's blue column headers and vertical row labels.
    for j,metric in enumerate(METRICS):
        pos=axs[0,j].get_position();y=pos.y1+.018
        fig.add_artist(Rectangle((pos.x0,y),pos.width,.040,transform=fig.transFigure,
                                 facecolor='#DCE5F4',edgecolor='none',clip_on=False))
        fig.text(pos.x0+pos.width/2,y+.020,metric,ha='center',va='center',fontsize=10)
    for i,(_,label) in enumerate(PARAMETERS):
        pos=axs[i,-1].get_position();x=pos.x1+.014
        fig.add_artist(Rectangle((x,pos.y0),.035,pos.height,transform=fig.transFigure,
                                 facecolor='#DCE5F4',edgecolor='none',clip_on=False))
        fig.text(x+.0175,pos.y0+pos.height/2,label,ha='center',va='center',rotation=270,fontsize=9)
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'sensitivity_rank256_melgene_lines.{ext}',dpi=340,facecolor='white')
    plt.close(fig)
    with (audit/'sensitivity_line_values.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    (audit/'sensitivity_line_provenance.json').write_text(json.dumps({
        'metric_order':METRICS,'parameters':[p[0] for p in PARAMETERS],'point_count':60,
        'line_checks':line_checks,'source_sha256':sources,
        'y_limits_by_metric':dict(zip(METRICS,LIMITS)),'same_y_limits_within_each_metric':True,
        'x_axis':'tested parameter levels equally spaced','error_bars':False,
        'reference_pdf':'D:/基因方向/04_已看MELGene：用于疾病–基因关联预测的知识增强型多模型集成学习方法/bbag172 (1).pdf',
        'reference_figure':4,'reference_page':8,'training':False,'inference':False,'new_evaluation':False,
    },ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Sensitivity lines: 3 x 4 panels, 60 saved means, no model execution.')


if __name__=='__main__':
    main()
