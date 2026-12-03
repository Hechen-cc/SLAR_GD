"""Render external-evaluation figures/tables from the completed 93 summary.

No training, model inference or changes to original experimental results.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/rank256_external_comparison/summary/summary.json"
OUT = ROOT / "output/pdf/20261112_external_comparison"
SUPPLEMENT = ROOT / "manuscript/supplementary/external_comparison"
ORDER = ("hergepred", "kdgene", "hgb_structure_rank256", "hgb_lore_concat_rank256", "hgb_lore_sirer_rank256")
LABELS = ("HerGePred", "KDGene", "S", "S + L", "SLAR_GD")
METRICS = ("AP", "NDCG@10", "MRR", "P@1", "R@10", "HR@10")
COLOURS = ("#8CA5BC", "#AA9DBA", "#AFB8C2", "#79ADA3", "#D58E7C")


def cell(value, std=None, *, decoration=None):
    number = f"{value:.6f}"
    if decoration:
        number = "\\" + decoration + "{" + number + "}"
    if std is not None:
        return r"\shortstack[r]{$" + number + r"$\\[-1pt]$\pm" + f"{std:.6f}" + r"$}"
    return "$" + number + "$"


def ranked_table(summary, group):
    models = summary["summaries"][group]
    ranked = {m: sorted({models[name][m]["mean"] for name in ORDER}, reverse=True) for m in METRICS}
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule",
             "方法/配置 & " + " & ".join(METRICS) + r"\\\midrule"]
    for name, label in zip(ORDER, LABELS):
        cells = []
        for metric in METRICS:
            value = models[name][metric]
            decoration = "mathbf" if value["mean"] == ranked[metric][0] else (
                "underline" if value["mean"] == ranked[metric][1] else None)
            cells.append(cell(value["mean"], value["seed_std"], decoration=decoration))
        lines.append(label.replace(" + ", "+").replace("_", r"\_") + " & " + " & ".join(cells) + r"\\")
    lines.append(r"\bottomrule\end{tabular*}")
    return "\n".join(lines)


def draw(summary):
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 9.5, "pdf.fonttype": 42,
        "svg.fonttype": "none", "text.color": "#263541",
        "axes.labelcolor": "#263541", "xtick.color": "#526571",
        "ytick.color": "#263541", "axes.unicode_minus": True,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 2.8), sharey=True)
    fig.subplots_adjust(left=.235, right=.985, bottom=.21, top=.88, wspace=.23)
    for index, (axis, metric) in enumerate(zip(axes, ("AP", "NDCG@10"))):
        values = np.array([summary["summaries"]["all_external_targets"][name][metric]["mean"] for name in ORDER])
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E5E9EC", linewidth=.65)
        bars = axis.barh(np.arange(len(ORDER)), values, height=.57, color=COLOURS)
        np.testing.assert_array_equal([b.get_width() for b in bars], values)
        for row, value in enumerate(values):
            axis.annotate(f"{value:.6f}", (value, row), xytext=(4, 0),
                          textcoords="offset points", va="center", fontsize=8.3,
                          fontweight="bold" if row == len(ORDER)-1 else "normal")
        axis.set_xlim(0, .48)
        axis.set_xticks([0, .1, .2, .3, .4])
        axis.set_xlabel("Macro AP" if metric == "AP" else "NDCG@10", labelpad=6)
        axis.set_yticks(np.arange(len(ORDER)), LABELS)
        axis.set_ylim(4.65, -.65)
        axis.tick_params(axis="both", length=0, pad=6)
        axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
        axis.text(0, 1.065, f"({'ab'[index]})", transform=axis.transAxes,
                  fontsize=11, fontweight="bold", va="bottom")
    for extension in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"external_comparison_ap_ndcg.{extension}", dpi=320)
    fig.savefig(ROOT / "manuscript/figures/external_comparison_ap_ndcg.pdf")
    plt.close(fig)


def write_supplement(summary):
    lines = [r"\documentclass[UTF8,10pt]{ctexart}",
             r"\usepackage[a4paper,margin=18mm]{geometry}",
             r"\usepackage{amsmath,booktabs,array,longtable,hyperref}",
             r"\setmainfont{Times New Roman}",
             r"\setlength{\parindent}{1em}",
             r"\renewcommand{\thetable}{S\arabic{table}}\setcounter{table}{10}",
             r"\begin{document}",
             r"\begin{center}\large\bfseries ClinVar跨数据库评价：逐种子与文献覆盖子组结果\end{center}",
             "本补充材料对应正文的外部数据库验证。完整队列为48种疾病、132个基因和150个关联；各疾病均在统一的完整候选集合内评价。三个种子为20260826、20260926、20261026。S为关联结构分支，S+L为结构与文献语义分支。",
             r"\section*{逐种子结果}",
             r"\begin{center}\fontsize{8pt}{10.5pt}\selectfont",
             r"\begin{longtable}{@{}llrrrrrr@{}}",
             r"\caption{完整外部队列上的逐种子六指标。}\label{tab:external-seeds}\\",
             r"\toprule 方法/配置 & 种子 & AP & NDCG@10 & MRR & P@1 & R@10 & HR@10\\\midrule\endfirsthead",
             r"\toprule 方法/配置 & 种子 & AP & NDCG@10 & MRR & P@1 & R@10 & HR@10\\\midrule\endhead"]
    primary = summary["summaries"]["all_external_targets"]
    for name, label in zip(ORDER, LABELS):
        for seed in summary["seeds"]:
            lines.append(label.replace(" + ", "+").replace("_", r"\_") + " & " + str(seed) + " & " + " & ".join(
                cell(primary[name][metric]["per_seed"][str(seed)]) for metric in METRICS) + r"\\")
        lines.append(r"\addlinespace[3pt]")
    lines += [r"\bottomrule\end{longtable}\end{center}",
              "主模型各种子使用相同的监督校准样本编号，改变结构分解、PCA、评分器及类别平衡的随机性。HerGePred和KDGene均在全部基准关联上按预设种子拟合。",
              r"\section*{无直接文献支持的外部目标}",
              "将既无LORE成对向量、也无对齐关系陈述的外部关联定义为预设子组，共18个关联、涉及14种疾病。各方法保留完整评价中的同一候选池和原始名次，仅将指标中的阳性目标限定为该子组。未对输入文献进行屏蔽，也未删除具有文献信息的竞争候选。该子组不含阳性目标的疾病不计入宏平均。",
              r"\begin{table}[!ht]\centering\fontsize{8pt}{11pt}\selectfont",
              r"\caption{无直接文献支持目标子组的排序表现。}\label{tab:external-no-direct}",
              ranked_table(summary, "targets_without_direct_literature"),
              r"\par\vspace{4pt}\footnotesize 各项为三个种子的疾病宏平均值的均值$\pm$样本标准差。粗体及下划线分别标记同列最高和第二高均值。",
              r"\end{table}",
              "完整模型与KDGene的AP分别为0.144262和0.145088，配对均值差为$-0.000827$，95\%区间为$[-0.049406,0.044134]$。完整模型与结构分支的AP差为$-0.005004$，区间为$[-0.016902,0.003773]$。该子组的比较区间覆盖零。",
              r"\clearpage\section*{疾病配对统计}",
              "先对每个疾病的三个种子结果取均值，再以疾病为单位进行10,000次配对自助重采样，构建百分位数95\%区间。主要检验为完整模型相对KDGene及HerGePred的AP差，采用99,999次双侧随机符号翻转，两个P值进行Holm校正。种子重复不作为独立疾病。",
              r"\begin{table}[!ht]\centering\small",
              r"\caption{完整队列上两项主要AP比较。}\label{tab:external-primary-tests}",
              r"\begin{tabular}{@{}lrrrr@{}}\toprule 参照 & $\Delta$AP & 95\%区间 & 双侧$P$ & Holm校正$P$\\\midrule"]
    for test in summary["primary_AP_tests"]:
        contrast = next(c for c in summary["paired_contrasts"] if c["target_group"] == "all_external_targets" and c["metric"] == "AP" and c["reference"] == test["reference"])
        label = LABELS[ORDER.index(test["reference"])]
        lines.append(f"{label} & ${test['mean_difference']:+.6f}$ & $[{contrast['CI95_low']:+.6f},{contrast['CI95_high']:+.6f}]$ & ${test['two_sided_p']:.5f}$ & ${test['holm_adjusted_p']:.5f}$" + r"\\")
    lines += [r"\bottomrule\end{tabular}\end{table}",
              r"\begin{center}\fontsize{8pt}{11pt}\selectfont",
              r"\begin{longtable}{@{}lllrrr@{}}",
              r"\caption{AP与NDCG@10的疾病配对差及区间。}\label{tab:external-paired}\\",
              r"\toprule 目标组 & 完整模型减参照 & 指标 & 均值差 & 区间下限 & 区间上限\\\midrule\endfirsthead",
              r"\toprule 目标组 & 完整模型减参照 & 指标 & 均值差 & 区间下限 & 区间上限\\\midrule\endhead"]
    for contrast in summary["paired_contrasts"]:
        if contrast["metric"] not in ("AP", "NDCG@10"):
            continue
        group = "完整队列" if contrast["target_group"] == "all_external_targets" else "无直接文献目标"
        label = LABELS[ORDER.index(contrast["reference"])].replace(" + ", "+")
        lines.append(" & ".join([group, label, contrast["metric"],
                                 f"${contrast['mean_difference']:+.6f}$", f"${contrast['CI95_low']:+.6f}$", f"${contrast['CI95_high']:+.6f}$"]) + r"\\")
    lines += [r"\bottomrule\end{longtable}\end{center}",
              "区间均为各比较的逐项95\%区间；Holm校正适用于上表预设的两项主要AP检验。各方法全部六指标的配对差保存在随附CSV及原始汇总JSON中。",
              r"\section*{数据来源与队列定义}",
              "ClinVar表格于2026年11月11日下载（HTTP所示最后修改日期为2026年11月9日），疾病级分类通过另存的官方XML逐条核查。采用GRCh38、唯一基因及精确疾病CUI映射，变异级和对应单疾病RCV的胚系分类均须为致病或可能致病且达到至少两星。同一疾病--基因对的多个支持变异合并为一个目标。",
              "队列排除全部基准已知关联及主模型监督校准中抽取的未标注背景对；统一排除规则作用于各方法的完整候选集合。132个外部目标对具有直接文献向量或对齐陈述，18对同时缺少两者。公共文献保持固定，本评价的研究对象是跨数据库关联恢复。原始表格与官方XML的独立检索时间、RCV版本、映射及接受/拒绝理由随数据清单保留。",
              r"\end{document}"]
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    (SUPPLEMENT / "external_comparison_supplement.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for filename, records in (("paired_all_metrics.csv", summary["paired_contrasts"]),
                              ("primary_AP_tests.csv", summary["primary_AP_tests"])):
        with (SUPPLEMENT / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)


def main():
    summary = json.loads(SOURCE.read_text(encoding="utf-8"))
    assert summary["status"] == "complete" and len(summary["source_jobs"]) == 9
    assert summary["diseases"] == 48 and summary["positive_pairs"] == 150
    assert summary["seeds"] == [20260826, 20260926, 20261026]
    OUT.mkdir(parents=True, exist_ok=True)
    draw(summary)
    write_supplement(summary)
    (OUT / "table_external.tex").write_text(ranked_table(summary, "all_external_targets") + "\n", encoding="utf-8")
    provenance = {"status": "complete", "source_summary": str(SOURCE),
                  "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  "bundle_sha256": summary["bundle_sha256"], "source_jobs": 9,
                  "plotted_metrics": ["AP", "NDCG@10"], "uncertainty_bars": False,
                  "data": {metric: {name: summary['summaries']['all_external_targets'][name][metric]['mean'] for name in ORDER} for metric in METRICS}}
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT / "external_comparison_ap_ndcg.pdf")


if __name__ == "__main__":
    main()
