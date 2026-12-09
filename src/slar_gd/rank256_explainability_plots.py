"""Figures and tables from committed attribution snapshots; no model loading."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .rank256_explainability import (
    ATTRIBUTE_LABELS, CASES, GROUP_LABELS, GROUPS, atomic_json, digest,
    load_arrays, read_json, sha256, write_csv,
)

COLORS = ("#86A9C0", "#B4A5C9", "#CBB99B", "#76A7A0", "#D0A0AA", "#A6B98D")
SHORT_GROUPS = ("Directional\npropagation", "Matrix\ncompletion", "Weighted\npaths",
                "Literature\nrepresentation", "Source\nstatistics", "Wording\ncomposition")


def _snapshot(folder, stem, contract_sha):
    meta = read_json(Path(folder) / (stem + ".json"))
    if meta["identity"]["contract_sha256"] != contract_sha:
        raise ValueError("Figure snapshot belongs to another explanation experiment")
    return load_arrays(folder, stem, meta["identity"])[0]


def collect_results(output):
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    contract, contract_sha = manifest["contract"], manifest["contract_sha256"]
    if digest(contract) != contract_sha:
        raise ValueError("Explanation manifest digest differs")
    reports, points = [], []
    for folder in sorted((output / "global").glob("fold_??")):
        if not (folder / "result.json").is_file():
            continue
        report = read_json(folder / "result.json")
        if (report["identity"]["contract_sha256"] != contract_sha
                or report["attribution_snapshot_sha256"] != sha256(folder / "attributions.npz")):
            raise ValueError("Attribution result identity/checksum differs")
        inputs = _snapshot(folder, "inputs", contract_sha)
        values = _snapshot(folder, "attributions", contract_sha)
        from .rank256_explainability import validate_additivity
        validate_additivity(values["phi"], values["base"][0], values["raw"], values["probability"])
        # Rebuild the summary from verified saved values to catch edits to result.json.
        from .rank256_explainability_runtime import _cohort_summary
        for name, cohort in (("uniform", 0), ("statement_covered", 1)):
            if report[name] != _cohort_summary(values["phi"], inputs["rows"], cohort):
                raise ValueError("Stored attribution summaries differ from their saved SHAP values")
        reports.append(report)
        covered = inputs["rows"][:, 2] == 1
        if covered.any():
            points.append((inputs["features"][covered, 23:30], values["phi"][covered, 23:30]))
    rows = []
    for name in ("uniform", "statement_covered"):
        blocks = [r[name] for r in reports if r[name] is not None]
        for i, group in enumerate(GROUPS):
            if blocks:
                rows.append(dict(population=name, group=group, label=GROUP_LABELS[i], folds=len(blocks),
                                 mean_abs_shap=float(np.mean([b["group_mean_abs"][i] for b in blocks])),
                                 mean_signed_shap=float(np.mean([b["group_mean_signed"][i] for b in blocks])),
                                 sampled_rows=sum(b["rows"] for b in blocks),
                                 disease_fold_records=sum(b["diseases"] for b in blocks)))
    cases = None
    if (output / "cases/result.json").is_file():
        cases = read_json(output / "cases/result.json")
        if cases["identity"]["contract_sha256"] != contract_sha:
            raise ValueError("Case attributions refer to another experiment")
        inputs = _snapshot(output / "cases", "inputs", contract_sha)
        values = _snapshot(output / "cases", "attributions", contract_sha)
        if len(cases["rows"]) != len(inputs["rows"]):
            raise ValueError("Case result/snapshot row count differs")
        from .rank256_explainability import group_values, validate_additivity
        validate_additivity(values["phi"], values["base"][0], values["raw"], values["probability"])
        grouped = group_values(values["phi"])
        for i, row in enumerate(cases["rows"]):
            if any(float(row[key]) != grouped[i, j] for j, key in enumerate(GROUPS)):
                raise ValueError("Case result was edited independently of its SHAP snapshot")
    summary = dict(contract_sha256=contract_sha, smoke=contract["smoke"],
                   global_folds_completed=len(reports), official_tenfold_complete=len(reports) == 10,
                   cases_complete=cases is not None, global_group_importance=rows,
                   attribution_space="raw binary log-odds", classifier_training=False,
                   performance_metrics_recomputed=False, groups_are_summed_column_attributions=True)
    atomic_json(output / "summary.json", summary)
    if rows:
        write_csv(output / "global_group_importance.csv", rows, list(rows[0]))
    attribute_rows = []
    blocks = [r["statement_covered"] for r in reports if r["statement_covered"]]
    if blocks:
        for j, name in enumerate(ATTRIBUTE_LABELS):
            attribute_rows.append(dict(attribute=name, mean_abs_shap=float(np.mean([b["attribute_mean_abs"][j] for b in blocks])),
                                       population="statement_covered", folds=len(blocks)))
        write_csv(output / "statement_attribute_importance.csv", attribute_rows, list(attribute_rows[0]))
    return summary, points, cases, attribute_rows


def _save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(folder / (name + "." + extension), bbox_inches="tight", dpi=300, facecolor="white")


def _group_panel(ax, rows):
    rows = [r for r in rows if r["population"] == "uniform"]
    values = np.array([r["mean_abs_shap"] for r in rows])
    order = np.argsort(values, kind="stable")
    ax.barh(np.arange(len(order)), values[order], color=np.array(COLORS)[order], height=0.62)
    ax.set_yticks(np.arange(len(order)), [GROUP_LABELS[i] for i in order])
    ax.set_xlabel("Mean |group SHAP value| (log-odds)")
    maximum = values.max(initial=0)
    ax.set_xlim(0, max(maximum * 1.24, 0.01))
    for y, index in enumerate(order):
        ax.text(values[index] + max(maximum * .025, .0001), y, f"{values[index]:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", color="#E5E8EC", linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _attribute_panel(ax, points, importance):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    values = np.vstack([p[0] for p in points])
    phi = np.vstack([p[1] for p in points])
    rng = np.random.default_rng(7904)
    # Display subsampling is deterministic and does not affect any reported mean.
    shown = np.sort(rng.choice(len(phi), min(4000, len(phi)), replace=False))
    order = np.argsort([r["mean_abs_shap"] for r in importance], kind="stable")
    cmap = LinearSegmentedColormap.from_list("attribute_value", ["#80AAC2", "#D48784"])
    for y, index in enumerate(order):
        feature = values[shown, index]
        low, high = np.quantile(values[:, index], [.05, .95])
        color = np.clip((feature - low) / (high - low), 0, 1) if high > low else np.full(len(feature), .5)
        jitter = rng.uniform(-.22, .22, len(shown))
        ax.scatter(phi[shown, index], y + jitter, c=color, cmap=cmap, vmin=0, vmax=1,
                   s=5, alpha=.55, linewidths=0, rasterized=True)
    ax.set_yticks(np.arange(7), [ATTRIBUTE_LABELS[i] for i in order])
    ax.axvline(0, color="#999999", linewidth=.8)
    ax.set_xlabel("SHAP value (log-odds)")
    ax.set_title("Candidates with aligned statements", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    cb = ax.figure.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), ax=ax, fraction=.04, pad=.025)
    cb.set_ticks([0, 1], labels=["Low", "High"])
    cb.set_label("Attribute value", fontsize=9)


def _case_panel(ax, cases):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    rows = [r for r in cases["rows"] if not r["comparison"]]
    matrix = np.array([[r[k] for k in GROUPS] for r in rows])
    limit = max(float(np.max(np.abs(matrix))), 1e-6)
    cmap = LinearSegmentedColormap.from_list("attribution", ["#7EA5BD", "#FAFAFA", "#D28D82"])
    image = ax.imshow(matrix, cmap=cmap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    labels = [f"{r['case_label'].split()[0]} · {r['rank']}  {r['gene_symbol']}" + (" †" if r["known_alias"] else "") for r in rows]
    ax.set_yticks(np.arange(len(rows)), labels, fontsize=8)
    ax.set_xticks(np.arange(6), SHORT_GROUPS, fontsize=8)
    for i in range(len(rows)):
        for j in range(6):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="#26323A" if abs(matrix[i, j]) < limit * .8 else "white")
    for i in range(1, len(rows)):
        if rows[i]["case"] != rows[i - 1]["case"]:
            ax.axhline(i - .5, color="white", linewidth=2.5)
    ax.figure.colorbar(image, ax=ax, fraction=.025, pad=.02, label="Group SHAP value (log-odds)")
    ax.tick_params(length=0)
    ax.set_title("Frozen full-data case model", fontsize=10)


def make_figures(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    summary, points, cases, attributes = collect_results(output)
    figures = output / "figures"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.linewidth": .8})
    if summary["global_folds_completed"]:
        fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
        _group_panel(ax, summary["global_group_importance"])
        _save(fig, figures, "global_group_importance"); plt.close(fig)
    if points:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        _attribute_panel(ax, points, attributes)
        _save(fig, figures, "statement_attribute_summary"); plt.close(fig)
    if cases:
        fig, ax = plt.subplots(figsize=(10, max(5, sum(not r["comparison"] for r in cases["rows"]) * .32)), layout="constrained")
        _case_panel(ax, cases)
        _save(fig, figures, "case_group_heatmap"); plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True, layout="constrained")
        for ax, row, (_, _, title) in zip(axes, cases["pairwise_contrasts"], CASES):
            vals = [row[k] for k in GROUPS]
            ax.barh(np.arange(6), vals, color=["#D28D82" if v >= 0 else "#7EA5BD" for v in vals], height=.6)
            ax.axvline(0, color="#999999", linewidth=.8)
            ax.set_yticks(np.arange(6), GROUP_LABELS, fontsize=9)
            ax.set_xlabel("Difference in group SHAP values")
            ax.set_title(f"{title}\n{row['first_gene']} − {row['comparison_gene']} (rank {row['comparison_rank']})", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
        _save(fig, figures, "case_pairwise_contrasts"); plt.close(fig)
    if summary["global_folds_completed"] and points and cases:
        fig = plt.figure(figsize=(16, 11), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.35])
        a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
        _group_panel(a, summary["global_group_importance"])
        _attribute_panel(b, points, attributes)
        _case_panel(c, cases)
        for label, ax in zip(("(a)", "(b)", "(c)"), (a, b, c)):
            ax.text(-.07, 1.05, label, transform=ax.transAxes, fontweight="bold", fontsize=14)
        _save(fig, figures, "interpretability_overview"); plt.close(fig)
    lines = ["# 最终模型可解释性分析", "", f"全局已完成折数：{summary['global_folds_completed']}。",
             f"三个癌种案例：{'已完成' if cases else '本次未完成'}。", "",
             "全局重要性先在每个候选上对组内带符号SHAP值求和，再取绝对值，疾病内平均后等权汇总疾病和折。",
             "陈述属性图是有陈述候选的条件分析，未混入全候选抽样的全局均值。点的颜色按各属性自身取值映射；绘图抽样不改变均值。",
             "归因解释冻结HGB的原始log-odds输出，各贡献与基线之和等于该输出。",
             "文献PCA作为整体解释，不跨折对齐单个主成分。六组为逐列归因的带符号汇总，不是另外求解的组Shapley游戏。", "",
             "案例保留原Top-K和原始名次。†表示FPEVF/DEPDC5已知别名，保留归因但不计作新发现。",
             "对比图固定比较原第1名与原第100名（若指定其他比较名次则遵从命令参数），展示得分差的组成。",
             "case结果分别保留文献核查PMID与LORE原始陈述示例；只有来源映射和统计数均核对一致时才标记source_alignment_and_counts_match。",
             "未核对一致的同MeSH/基因材料标记为参考材料，不称作实际模型输入；原始LORE措辞分类不等同于生物学因果结论。", "",
             "本脚本没有训练分类器、重算性能指标或修改原始结果。完整输入、SHAP数组、分块断点和SHA均保存在本目录。"]
    if summary["smoke"]:
        lines.insert(2, "这是冻结真实模型的缩小流程检查，不作为正式十折归因结果。")
    (output / "REPORT_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"explainability_report={output / 'REPORT_zh.md'}", flush=True)
    print(f"figures={figures}", flush=True)
    return summary
