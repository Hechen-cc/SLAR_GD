"""Separate presentation of held-out ranking margins and old candidate context."""
from pathlib import Path

import numpy as np

from .rank256_explainability import (GROUPS, GROUP_LABELS, atomic_json, digest, load_arrays,
                                    read_json, sha256, validate_additivity, write_csv)
from .rank256_rank_explanation import VERSION, ATTRIBUTE_LABELS, summarize_records, contrast_records


def _load(folder, stem, contract_sha):
    metadata = read_json(Path(folder) / (stem + ".json"))
    if metadata["identity"]["contract_sha256"] != contract_sha:
        raise ValueError("Snapshot belongs to another explanation experiment")
    return load_arrays(folder, stem, metadata["identity"])[0]


def _save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(folder / f"{name}.{suffix}", bbox_inches="tight", dpi=300, facecolor="white")


def export_existing_context(context, output):
    """Replot verified saved 79 arrays only; no writes to their source directory."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .rank256_explainability_runtime import _cohort_summary
    from .rank256_explainability_plots import _group_panel, _attribute_panel, _case_panel
    source, target = Path(context["source_directory"]), Path(output) / "supplement_existing79"
    contract_sha = context["source_contract_sha256"]
    target.mkdir(parents=True, exist_ok=True)
    groups, attributes, points = [], [], []
    for fold in range(1, 11):
        folder = source / f"global/fold_{fold:02d}"
        arrays, values = _load(folder, "inputs", contract_sha), _load(folder, "attributions", contract_sha)
        groups.append(_cohort_summary(values["phi"], arrays["rows"], 0))
        covered = arrays["rows"][:, 2] == 1
        if covered.any():
            attributes.append(_cohort_summary(values["phi"], arrays["rows"], 1))
            points.append((arrays["features"][covered, 23:30], values["phi"][covered, 23:30]))
    rows = [dict(population="uniform", group=k, mean_abs_shap=float(np.mean([v["group_mean_abs"][j] for v in groups])))
            for j, k in enumerate(GROUPS)]
    write_csv(target / "uniform_candidate_importance.csv", rows, list(rows[0]))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    _group_panel(ax, rows)
    audit = context["original_uniform_sample"]
    ax.set_title(f"Uniform candidate context: {audit['heldout_positives']} held-out positives / {audit['rows']:,} rows", fontsize=10)
    _save(fig, target, "uniform_candidate_context"); plt.close(fig)
    if attributes:
        attr_rows = [dict(attribute=label, mean_abs_shap=float(np.mean([a["attribute_mean_abs"][j] for a in attributes])))
                     for j, label in enumerate(ATTRIBUTE_LABELS)]
        write_csv(target / "statement_attribute_context.csv", attr_rows, list(attr_rows[0]))
        fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
        _attribute_panel(ax, points, attr_rows)
        order = np.argsort([a["mean_abs_shap"] for a in attr_rows], kind="stable")
        ax.set_yticks(np.arange(7), [ATTRIBUTE_LABELS[j] for j in order])
        ax.set_title("Statement-covered candidate context", fontsize=10)
        _save(fig, target, "statement_attribute_context"); plt.close(fig)
    case_path = source / "cases/result.json"
    if case_path.is_file():
        cases = read_json(case_path)
        case_meta = read_json(source / "cases/inputs.json")
        shap_meta = read_json(source / "cases/attributions.json")
        if (cases["identity"] != case_meta["identity"]
                or (context.get("case_model_sha256") is not None
                    and cases["identity"].get("model_sha256") != context["case_model_sha256"])
                or shap_meta["identity"] != dict(case_meta["identity"], feature_snapshot_sha256=sha256(source / "cases/inputs.npz"))):
            raise ValueError("Original case model/snapshot lineage differs")
        inputs = _load(source / "cases", "inputs", contract_sha)
        values = _load(source / "cases", "attributions", contract_sha)
        validate_additivity(values["phi"], values["base"][0], values["raw"], values["probability"])
        from .rank256_explainability import group_values
        grouped = group_values(values["phi"])
        if cases["identity"]["contract_sha256"] != contract_sha or len(cases["rows"]) != len(inputs["rows"]):
            raise ValueError("Case lineage or row count differs")
        for i, r in enumerate(cases["rows"]):
            if any(r[k] != grouped[i, j] for j, k in enumerate(GROUPS)):
                raise ValueError("Case exported contribution differs from its original SHAP array")
        fig, ax = plt.subplots(figsize=(10, 6.3), layout="constrained")
        _case_panel(ax, cases)
        _save(fig, target, "full_data_case_attributions"); plt.close(fig)
        atomic_json(target / "case_score_comparisons.json", dict(source_contract_sha256=contract_sha,
            scope="original full-data case candidates; rank 100 is a candidate comparator, not a negative",
            original_pairwise_contrasts=cases["pairwise_contrasts"]))
    atomic_json(target / "source_and_scope.json", dict(source_contract_sha256=contract_sha,
        original_uniform_sample=audit, changed_data=False, attribute_labels=list(ATTRIBUTE_LABELS),
        scope="candidate score context; not attribution of ranking-performance gain"))
    captions = ["# 原79结果的表述修正", "",
        "均匀候选图：十折内预先均匀抽取的候选之平均绝对组归因，描述普通候选评分相对训练路径基线的变化。",
        f"实际样本为{audit['rows']}行，其中留出正例{audit['heldout_positives']}行，不代表留出正例整体的归因分布。",
        "属性图：仅对有陈述候选进行条件分析；第23列为log1p(唯一PMID数)，第29列为否定与因果/关联措辞共存标记。",
        "案例图：全数据模型原Top-5未知候选的评分归因，已知别名FPEVF/DEPDC5保留原名次并标注。",
        "案例中的原第100名是候选比较对象，不是随机阴性；原第1名与它的归因差解释二者的原始分差。",
        "这些图与留出正例的排序分差图分别输出，不混为同一模型/评估样本。",
        "措辞归因的大小不替代现有措辞置乱及消融对排序增量的结论。"]
    (target / "CAPTIONS_zh.md").write_text("\n".join(captions) + "\n", encoding="utf-8")


def summarize_and_plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .rank256_explainability_plots import COLORS
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    contract, contract_sha = manifest["contract"], manifest["contract_sha256"]
    if contract.get("version") != VERSION or digest(contract) != contract_sha:
        raise ValueError("Rank-explanation manifest changed")
    reports = []
    for folder in sorted(output.glob("fold_??")):
        if not (folder / "result.json").exists():
            continue
        report = read_json(folder / "result.json")
        if report["identity"]["contract_sha256"] != contract_sha or report["attributions_sha256"] != sha256(folder / "attributions.npz"):
            raise ValueError("Rank-explanation fold identity/checksum differs")
        arrays, values = _load(folder, "inputs", contract_sha), _load(folder, "attributions", contract_sha)
        validate_additivity(values["phi"], values["base"][0], values["raw"], values["probability"])
        plans = read_json(folder / "inputs.json")["details"]["query_plans"]
        records = contrast_records(plans, values["phi"], values["raw"], values["probability"], report["identity"]["fold"])
        for name, expected in report["summary"].items():
            if name.startswith("reference_draw_"):
                actual = summarize_records(records, "uniform_unlabelled_reference", repeat=int(name.rsplit("_", 1)[1]))
            else:
                kind, stratum = name.split("/")
                policy = "tied" if kind == "top_k_boundary_tied" else "non_tied" if kind == "top_k_boundary" else "all"
                actual = summarize_records(records, "top_k_boundary" if kind == "top_k_boundary_tied" else kind,
                                           stratum, tie_policy=policy)
            if actual != expected:
                raise ValueError("Stored rank-margin summaries disagree with original attribution snapshots")
        reports.append(report)
    merged = {}
    keys = sorted({key for report in reports for key in report["summary"]})
    for key in keys:
        available = [r["summary"][key] for r in reports if r["summary"][key] is not None]
        if not available:
            merged[key] = None
            continue
        merged[key] = dict(folds_with_data=len(available),
            group_mean_delta=np.mean([a["group_mean_delta"] for a in available], axis=0).tolist(),
            mean_raw_margin=float(np.mean([a["mean_raw_margin"] for a in available])),
            positive_fold_records=sum(a["positive_count"] for a in available),
            disease_fold_records=sum(a["disease_count"] for a in available),
            probability_tie_pairs=sum(a["probability_tie_pairs"] for a in available))
        if not np.isclose(sum(merged[key]["group_mean_delta"]), merged[key]["mean_raw_margin"], atol=1e-7, rtol=1e-7):
            raise ValueError("Across-fold signed margin aggregation lost additivity")
    summary = dict(version=contract["version"], contract_sha256=contract_sha, smoke=contract["smoke"],
        folds_completed=len(reports), official_tenfold_complete=len(reports) == 10,
        summary=merged, heldout_positive_fold_records=sum(r["heldout_positives"] for r in reports),
        rankable_positive_fold_records=sum(r["rankable_positives"] for r in reports),
        unrankable_positive_fold_records=sum(r["unrankable_genes"] for r in reports),
        boundary_probability_tie_pairs=sum(r["boundary_probability_tie_pairs"] for r in reports),
        scope="signed score margins of held-out positive genes; not AP/R@10 gain",
        aggregation=contract["aggregation"], model_training=False, performance_metrics_recomputed=False)
    atomic_json(output / "summary.json", summary)
    rows = [dict(contrast=key, **{k: v for k, v in value.items() if k != "group_mean_delta"},
                 **{group: v for group, v in zip(GROUPS, value["group_mean_delta"])})
            for key, value in merged.items() if value is not None]
    if rows:
        write_csv(output / "signed_score_margin_summary.csv", rows, list(rows[0]))
        panels = (("uniform_unlabelled_reference/all", "Held-out positives vs\nuniform unlabelled reference"),
                  ("top_k_boundary/top_k", f"Non-tied positives inside Top-{contract['k']} vs\nfirst excluded candidate"),
                  ("top_k_boundary/below_k", f"Non-tied positives outside Top-{contract['k']} vs\nlast included candidate"))
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True, layout="constrained")
        maximum = max(1e-6, max((abs(v) for key, _ in panels if merged.get(key) is not None for v in merged[key]["group_mean_delta"]), default=.1))
        for ax, (key, title) in zip(axes, panels):
            block = merged.get(key)
            ax.set_title(title, fontsize=10)
            ax.axvline(0, color="#888888", linewidth=.8)
            if block is None:
                ax.text(.5, .5, "No selected positives in this stratum", transform=ax.transAxes, ha="center", wrap=True)
            else:
                vals = block["group_mean_delta"]
                ax.barh(np.arange(6), vals, color=COLORS, height=.6)
                for y, v in enumerate(vals):
                    ax.text(v + maximum * (.025 if v >= 0 else -.025), y, f"{v:.3f}", va="center",
                            ha="left" if v >= 0 else "right", fontsize=8)
                ax.text(.02, -.28, f"{block['positive_fold_records']} positive–fold records; {block['disease_fold_records']} disease–fold records",
                        transform=ax.transAxes, fontsize=8)
            ax.set_yticks(np.arange(6), GROUP_LABELS, fontsize=9)
            ax.set_xlim(-maximum * 1.25, maximum * 1.25)
            ax.set_xlabel("Mean signed contribution to score margin (log-odds)", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        _save(fig, output / "figures", "heldout_positive_score_margins"); plt.close(fig)
    lines = ["# 留出正例排序分差解释", "", f"已完成{len(reports)}折；本次分析范围是原79预选疾病中的全部可排序留出正例。",
        "同一正例的三次未标注参照抽样先平均，再疾病内平均，最后等权汇总疾病和折。三次抽样不是三次模型训练。",
        f"Top-{contract['k']}内正例与第{contract['k']+1}名比较；Top-{contract['k']}外正例与第{contract['k']}名比较。所有失败正例保留，不按归因大小筛选。",
        "各组带符号归因差之和等于原始log-odds分差。未标注参照没有被当作已验证阴性。",
        "float32概率并列时，原名次由稳定的基因编号顺序决定；这类并列在top_k_boundary_tied中单列，主边界图仅展示非并列比较，全部原始记录仍保留。",
        "分差归因回答具体评分比较，不量化AP或R@10提升；性能增量继续由原消融与置乱实验回答。",
        "措辞属性大SHAP值不能改写措辞置乱的既有结论。基因的生物学支持另见既有文献与网络分析。",
        "相关输入下贡献的分配依赖所声明的tree_path_dependent解释约定；六组是逐列带符号贡献之和，不声称因果效应。",
        "原79均匀候选图和全数据案例图可独立导出到supplement_existing79，不与本图合并。",
        "未重训模型、未拟合PCA、未改原排名或性能指标。"]
    if contract["smoke"]:
        lines.insert(2, "这是缩小流程检查，不作为正式十折解释结果。")
    (output / "REPORT_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
