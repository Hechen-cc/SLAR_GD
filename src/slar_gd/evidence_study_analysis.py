"""Saved-artifact verification and disease-clustered descriptive inference."""
from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path

import numpy as np

from .ablation_checkpoint import file_sha256
from .evidence_study_design import (VERSION, SECTIONS, SEMANTIC_PLAN, SPARSITY_PLAN, grid,
                                    condition_id, metric_blocks, matched_permutation, summarize)
from .rank256_experiments import array_sha256
from .sirer_parameter_sensitivity import read_json, contract_digest

PRIMARY = ("AP", "MRR", "P@1", "R@10")


def close(a, b, context):
    if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError(f"recalculation mismatch: {context}: {a} != {b}")


def contrasts(study):
    if study == "semantic":
        return [("full_minus_counts", ["counts_only"]),
                ("full_minus_training_shuffle_mean", [f"train_shuffle_{i}" for i in range(1, 4)]),
                ("full_minus_frozen_shuffle_mean", [f"frozen_shuffle_{i}" for i in range(1, 4)])]
    return [("full_minus_structure", ["structure"]), ("full_minus_structure_lore", ["structure_lore"])]


def query_groups(metadata):
    d, v = metadata["original_train_degree"], metadata["vector_coverage"]
    degree = "0" if d == 0 else "1-5" if d <= 5 else "6-20" if d <= 20 else ">20"
    coverage = "0" if v == 0 else "(0,0.01]" if v <= 0.01 else "(0.01,0.1]" if v <= 0.1 else ">0.1"
    return (("original_training_degree", degree), ("candidate_vector_coverage", coverage))


def audit_training(folder, condition, contract, fold, digest):
    from .fusion import balance_train_indices
    from .sirer_evidence_audit import summary_features
    history = read_json(folder / "training_state.json")
    if history != condition["training"] or history["contract_sha256"] != digest:
        raise ValueError("training checkpoint differs from condition report")
    snapshot = folder / "calibration_inputs.npz"
    if file_sha256(snapshot) != history["inputs"]["snapshot_sha256"]:
        raise ValueError("calibration archive checksum differs")
    seed = contract["seed"] + fold - 1
    definitions = grid(contract["study"])
    expected = {d["model"] for d in definitions}
    if set(history["models"]) != expected:
        raise ValueError("saved models do not match fixed study grid")
    with np.load(snapshot, allow_pickle=False) as a:
        if set(a.files) != set(history["inputs"]["array_hashes"]):
            raise ValueError("snapshot array set differs")
        for k, value in history["inputs"]["array_hashes"].items():
            if array_sha256(a[k]) != value:
                raise ValueError(f"calibration array hash differs: {k}")
        if not np.array_equal(summary_features(a["counts"]), a["features"][:, 23:]):
            raise ValueError("explicit properties differ from their source counts")
        balanced = balance_train_indices(np.arange(len(a["labels"]), dtype=np.int64), a["labels"], seed + 3001 + 97)
        if not np.array_equal(balanced, a["balanced_indices"]):
            raise ValueError("balanced sample indices differ")
        for definition in definitions:
            name = definition["model"]
            if name != definition["id"]:
                continue
            entry = history["models"][name]
            if entry["width"] != definition["width"] or file_sha256(folder / f"{name}.joblib") != entry["sha256"]:
                raise ValueError("model dimensions/checksum differ")
            params = {k: v for k, v in contract["anchor_params"].items() if k != "same_disease_repeats"}
            if params != entry["params"]:
                raise ValueError("model parameters differ")
            x = a["features"]
            if name.startswith("train_shuffle_"):
                x, audit, donors = matched_permutation(x, a["counts"], a["diseases"], seed=seed,
                                                       repeat=definition["repeat"], role=1)
                audit["donor_sha256"] = array_sha256(donors)
                if audit != entry["permutation_audit"]:
                    raise ValueError("training permutation reconstruction differs")
            elif entry["permutation_audit"] is not None:
                raise ValueError("unpermuted model has permutation history")
            if array_sha256(np.ascontiguousarray(x[:, :definition["width"]], dtype=np.float32)) != entry["training_features_sha256"]:
                raise ValueError("model training feature hash differs")
    return len(expected)


def record_queries(path, ids, fold, cid):
    import json
    current = {}; previous = -1
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            disease, setting = record["disease"], record["setting"]
            if type(disease) is not int or disease < 0 or setting not in ids or record["fold"] != fold or record["condition"] != cid:
                raise ValueError("invalid ranking record identity")
            if disease != previous:
                if disease <= previous:
                    raise ValueError("repeated or unordered disease block")
                if current:
                    if set(current) != set(ids):
                        raise ValueError("missing settings in disease block")
                    yield previous, current
                current, previous = {}, disease
            if setting in current:
                raise ValueError("duplicate query setting")
            current[setting] = record
    if current:
        if set(current) != set(ids):
            raise ValueError("missing final query settings")
        yield previous, current


def validate_query(records):
    base = records["full"]
    all_keys = set(base["positive_ranks"])
    keys = {s: set(base["subgroups"][s]["positive_ranks"]) for s in ("with_statement", "no_statement")}
    if keys["with_statement"] & keys["no_statement"] or (keys["with_statement"] | keys["no_statement"]) != all_keys:
        raise ValueError("statement positives do not partition the full query")
    n = base["candidate_count"]
    if type(n) is not int or n < 1 or not all_keys:
        raise ValueError("empty candidate/positive query")
    for gene in all_keys:
        if str(int(gene)) != gene or int(gene) < 0:
            raise ValueError("invalid positive gene index")
    for record in records.values():
        if record["candidate_count"] != n or set(record["positive_ranks"]) != all_keys or record["metadata"] != base["metadata"]:
            raise ValueError("candidate/positive sets or query strata differ between settings")
        sizes = 0
        for s in ("with_statement", "no_statement"):
            block, original = record["subgroups"][s], base["subgroups"][s]
            if type(block["candidate_count"]) is not int or not 0 <= block["candidate_count"] <= n or block["candidate_count"] != original["candidate_count"] or set(block["positive_ranks"]) != keys[s]:
                raise ValueError("subgroup candidates/positives differ")
            sizes += block["candidate_count"]
            for gene, rank in block["positive_ranks"].items():
                full_rank = record["positive_ranks"][gene]
                if (rank is None) != (full_rank is None) or rank is not None and rank > full_rank:
                    raise ValueError("subgroup rank contradicts full candidate rank")
        if sizes != n:
            raise ValueError("statement candidate groups do not partition the full candidate list")
        meta = record["metadata"]
        if any(type(meta[k]) is not int or meta[k] < 0 for k in ("original_train_degree", "retained_train_degree")) or any(not 0 <= meta[k] <= 1 for k in ("vector_coverage", "statement_coverage")):
            raise ValueError("invalid disease stratum metadata")


def bootstrap_diseases(values, replicates, seed):
    """Resample each disease's vector of fold observations as one cluster.

    Point estimate and each replicate are means of the fold-specific disease
    means, matching the main benchmark's equal-fold summary estimand.
    """
    diseases = sorted({d for _, d in values})
    folds = sorted({f for f, _ in values})
    d_index, f_index = {d: i for i, d in enumerate(diseases)}, {f: i for i, f in enumerate(folds)}
    x = np.zeros((len(diseases), len(folds), len(PRIMARY)), dtype=np.float64)
    present = np.zeros(x.shape[:2], dtype=np.float64)
    for (f, d), v in values.items():
        x[d_index[d], f_index[f]] = v; present[d_index[d], f_index[f]] = 1
    point = (x.sum(axis=0) / present.sum(axis=0)[:, None]).mean(axis=0)
    rng = np.random.default_rng(seed)
    samples = []
    probabilities = np.full(len(diseases), 1 / len(diseases))
    while sum(len(v) for v in samples) < replicates:
        size = min(32, replicates - sum(len(v) for v in samples))
        w = rng.multinomial(len(diseases), probabilities, size=size).astype(np.float64)
        denominator = w @ present
        valid = (denominator > 0).all(axis=1)
        if not valid.any():
            raise ValueError("too few disease clusters for fold-aware bootstrap")
        flattened = (w[valid] @ x.reshape(len(diseases), -1)).reshape(valid.sum(), len(folds), len(PRIMARY))
        samples.append((flattened / denominator[valid, :, None]).mean(axis=1))
    samples = np.vstack(samples)[:replicates]
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    return [{"metric": metric, "mean_difference": float(point[i]), "CI95_low": float(lo[i]), "CI95_high": float(hi[i]),
             "unique_diseases": len(diseases), "folds": len(folds), "disease_fold_pairs": len(values), "bootstrap_replicates": replicates}
            for i, metric in enumerate(PRIMARY)]


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def analyze(directory, output, bootstrap_replicates=2000, bootstrap_seed=20261028):
    from .evidence_study_runner import validate_fold
    from .sirer_parameter_sensitivity import METRIC_NAMES, atomic_json
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if output == directory or output.is_relative_to(directory):
        raise ValueError("derived output must be outside raw experiment directory")
    manifest, saved_summary = read_json(directory / "manifest.json"), read_json(directory / "summary.json")
    contract, digest = manifest["contract"], contract_digest(manifest["contract"])
    if digest != manifest["contract_sha256"] or saved_summary["contract_sha256"] != digest or contract["version"] != VERSION:
        raise ValueError("experiment contract differs")
    if contract["smoke"] or not saved_summary["official_tenfold_complete"] or manifest["folds_requested"] != 10:
        raise SystemExit("This report requires complete non-smoke official tenfold results")
    study = contract["study"]
    if contract["semantic_plan"] != (SEMANTIC_PLAN if study == "semantic" else None) or contract["sparsity_plan"] != (SPARSITY_PLAN if study == "sparsity" else None) or contract["grid"] != grid(study):
        raise ValueError("study design differs")
    for name, expected in contract["fingerprints"]["source_files_sha256"].items():
        if file_sha256(ROOT_PATH() / name, source=True) != expected:
            raise ValueError(f"experiment source differs: {name}")
    reports = saved_summary["fold_reports"]
    if [r["fold"] for r in reports] != list(range(1, 11)) or summarize(reports, manifest) != saved_summary:
        raise ValueError("incomplete folds or incorrect aggregate summary")
    output.mkdir(parents=True, exist_ok=True)
    metrics_fields = ["fold", "condition", "setting", "section", "disease", "candidate_count", "positive_count",
                      "original_train_degree", "retained_train_degree", "vector_coverage", "statement_coverage", *METRIC_NAMES]
    contrast_data, stratified, timings, verified = {}, {}, [], []
    tmp_metrics = output / "disease_metrics.csv.gz.tmp"
    try:
        with gzip.open(tmp_metrics, "wt", encoding="utf-8-sig", newline="", compresslevel=3) as metrics_stream:
            writer = csv.DictWriter(metrics_stream, fieldnames=metrics_fields); writer.writeheader()
            for report in reports:
                fold = report["fold"]
                print(f"auditing_study={study} fold={fold}", flush=True)
                validate_fold(report, contract, digest, fold)
                if read_json(directory / f"fold_{fold:02d}" / "result.json") != report:
                    raise ValueError("root summary differs from fold result")
                reference_queries = {}
                for retention in contract["retentions"]:
                    cid = condition_id(retention)
                    folder = directory / f"fold_{fold:02d}" / cid
                    condition = report["conditions"][cid]
                    if read_json(folder / "result.json") != condition:
                        raise ValueError("fold report differs from condition file")
                    models = audit_training(folder, condition, contract, fold, digest)
                    if file_sha256(folder / "disease_ranks.jsonl") != condition["disease_ranks_sha256"]:
                        raise ValueError("disease ranking log checksum differs")
                    ids = [d["id"] for d in grid(study)]
                    sums = {s: {name: {} for name in ids} for s in SECTIONS}
                    counts = {s: 0 for s in SECTIONS}
                    pair_count = queries = 0
                    perm_totals = {str(i): {k: 0 for k in ("rows", "statement_rows", "exchangeable_rows", "exchangeable_groups", "donor_moved_rows", "semantic_changed_rows")} for i in range(1, 4)} if study == "semantic" else {}
                    for disease, records in record_queries(folder / "disease_ranks.jsonl", ids, fold, cid):
                        validate_query(records)
                        base = records["full"]
                        identity = (base["candidate_count"], set(base["positive_ranks"]), base["metadata"]["original_train_degree"])
                        if retention == 1.0:
                            reference_queries[disease] = identity
                        elif reference_queries.get(disease) != identity:
                            raise ValueError("sparsity changed the test query or candidate protocol")
                        computed = {name: metric_blocks(record) for name, record in records.items()}
                        for section in computed["full"]:
                            counts[section] += 1
                        for name, sections in computed.items():
                            record = records[name]
                            for section, metrics in sections.items():
                                for metric, value in metrics.items():
                                    sums[section][name][metric] = sums[section][name].get(metric, 0.0) + value
                                block = record if section == "all" else record["subgroups"][section]
                                writer.writerow({"fold": fold, "condition": cid, "setting": name, "section": section, "disease": disease,
                                                 "candidate_count": block["candidate_count"], "positive_count": len(block["positive_ranks"]),
                                                 **record["metadata"], **metrics})
                                for dimension, group in query_groups(base["metadata"]):
                                    key = (fold, cid, name, section, dimension, group)
                                    entry = stratified.setdefault(key, {"n": 0, "sums": {m: 0.0 for m in METRIC_NAMES}})
                                    entry["n"] += 1
                                    for metric, value in metrics.items():
                                        entry["sums"][metric] += value
                        for contrast, controls in contrasts(study):
                            values = [computed["full"]["all"][m] - sum(computed[c]["all"][m] for c in controls) / len(controls) for m in PRIMARY]
                            contrast_data.setdefault((cid, contrast), {})[(fold, disease)] = values
                        for repeat, audit in perm_totals.items():
                            a = records[f"frozen_shuffle_{repeat}"]["permutation_audit"]
                            if set(a) != set(audit) or a["rows"] != base["candidate_count"] or not 0 <= a["semantic_changed_rows"] <= a["donor_moved_rows"] <= a["exchangeable_rows"] <= a["statement_rows"] <= a["rows"]:
                                raise ValueError("invalid evaluation permutation coverage")
                            for k, value in a.items():
                                if type(value) is not int or value < 0:
                                    raise ValueError("invalid permutation counter")
                                audit[k] += value
                        queries += 1; pair_count += base["candidate_count"]
                    if queries != condition["queries"] or pair_count != condition["candidate_pairs"] or counts != condition["subgroup_counts"] or perm_totals != condition["evaluation_permutation_audits"]:
                        raise ValueError("reconstructed query/subgroup/permutation counters differ")
                    if retention != 1.0 and queries != len(reference_queries):
                        raise ValueError("sparse condition omitted baseline queries")
                    for name in ids:
                        for section in SECTIONS:
                            expected = condition["settings"][name][section]
                            if set(sums[section][name]) != set(expected):
                                raise ValueError("missing metric in raw ranking log")
                            for metric, total in sums[section][name].items():
                                close(total / counts[section], expected[metric], f"{fold}/{cid}/{name}/{section}/{metric}")
                    for name, entry in condition["training"]["models"].items():
                        timings.append({"fold": fold, "condition": cid, "model": name, "fit_seconds": entry["fit_seconds"],
                                        "shared_calibration_build_seconds": condition["training"]["calibration_build_seconds"],
                                        "shared_evaluation_graph_seconds": condition["evaluation_graph_seconds"],
                                        "shared_evaluation_feature_seconds": condition["feature_seconds"],
                                        "model_prediction_seconds": condition["prediction_seconds"][name],
                                        "candidate_pairs": pair_count,
                                        "worker_lifetime_peak_RSS_bytes": condition["process_lifetime_peak_rss_bytes"]})
                    verified.append({"fold": fold, "condition": cid, "queries": queries, "models": models,
                                     "all_32_metrics_and_subgroups_recomputed": True, "calibration_and_training_controls_verified": True})
        tmp_metrics.replace(output / "disease_metrics.csv.gz")
    except BaseException:
        # A partial derived archive never masquerades as a verified report.
        raise

    summary_rows = []
    for row in saved_summary["summary"]:
        for metric, value in row["metrics"].items():
            summary_rows.append({"retention": row["retention"], "setting": row["setting"], "section": row["section"], "metric": metric,
                                 "mean": value["mean"], "std_across_folds": value["std"]})
    write_csv(output / "all_metrics.csv", summary_rows)
    ci_rows = []
    indexed_summary = {(condition_id(r["retention"]), r["setting"], r["section"]): r["metrics"] for r in saved_summary["summary"]}
    control_definitions = dict(contrasts(study))
    for (cid, contrast), values in contrast_data.items():
        print(f"bootstrap={cid}/{contrast} unit=disease", flush=True)
        for row in bootstrap_diseases(values, bootstrap_replicates, bootstrap_seed):
            metric = row["metric"]
            expected = indexed_summary[cid, "full", "all"][metric]["mean"] - np.mean([
                indexed_summary[cid, control, "all"][metric]["mean"] for control in control_definitions[contrast]])
            close(row["mean_difference"], float(expected), f"paired estimator/{cid}/{contrast}/{metric}")
            ci_rows.append({"condition": cid, "contrast": contrast, **row})
    write_csv(output / "paired_cluster_intervals.csv", ci_rows)
    # Strata are summarized within fold, then averaged over represented folds.
    strata_rows = {}
    for (fold, cid, name, section, dimension, group), entry in stratified.items():
        for metric, total in entry["sums"].items():
            key = (cid, name, section, dimension, group, metric)
            target = strata_rows.setdefault(key, {"fold_values": [], "queries": 0})
            target["fold_values"].append(total / entry["n"]); target["queries"] += entry["n"]
    write_csv(output / "stratified_metrics.csv", [
        {"condition": k[0], "setting": k[1], "section": k[2], "dimension": k[3], "group": k[4], "metric": k[5],
         "mean_of_fold_means": float(np.mean(v["fold_values"])), "represented_folds": len(v["fold_values"]), "disease_fold_queries": v["queries"]}
        for k, v in strata_rows.items()])
    write_csv(output / "runtime_and_memory.csv", timings)
    if study == "semantic":
        coverage_rows = []
        for report in reports:
            condition = report["conditions"][condition_id(1.0)]
            for phase in ("training", "evaluation"):
                entries = {k.rsplit("_", 1)[1]: v["permutation_audit"] for k, v in condition["training"]["models"].items() if k.startswith("train_shuffle_")} if phase == "training" else condition["evaluation_permutation_audits"]
                for repeat, entry in entries.items():
                    denominator = entry["statement_rows"]
                    coverage_rows.append({"fold": report["fold"], "phase": phase, "repeat": repeat,
                                          **{k: v for k, v in entry.items() if k != "donor_sha256"},
                                          "exchangeable_fraction_of_statement_rows": entry["exchangeable_rows"] / denominator if denominator else 0.0,
                                          "changed_fraction_of_statement_rows": entry["semantic_changed_rows"] / denominator if denominator else 0.0})
        write_csv(output / "permutation_coverage.csv", coverage_rows)
    lines = [f"# {'陈述语义对应关系' if study == 'semantic' else '训练关联稀疏'}：核验与配对分析", "",
             "完整官方十折；各折重训、全候选排序。总体及有／无陈述子列表均保留全部32项指标。", "",
             "| 训练关联保留率 | 分支 | 宏AP | MRR | P@1 | R@10 |", "|---|---|---:|---:|---:|---:|"]
    for row in saved_summary["summary"]:
        if row["section"] == "all":
            lines.append(f"| {row['retention']:.0%} | {row['setting']} | " + " | ".join(f"{row['metrics'][m]['mean']:.6f}" for m in PRIMARY) + " |")
    lines.extend(["", "## 配对差及疾病整组重采样区间", "",
                  "所有配对差为完整模型减对照。三个置乱分支先在同一疾病内平均，三个置乱重复不当作三个独立训练种子。", "",
                  "| 条件 | 对照差 | AP差 | 95%区间 |", "|---|---|---:|---|"])
    for row in ci_rows:
        if row["metric"] == "AP":
            lines.append(f"| {row['condition']} | {row['contrast']} | {row['mean_difference']:+.6f} | [{row['CI95_low']:+.6f}, {row['CI95_high']:+.6f}] |")
    lines.extend(["", "每次重采样以疾病为整组，保留该疾病在各折出现的全部记录；每个重采样仍先计算各折疾病均值，再对折取平均。",
                  "区间描述该基准上的疾病抽样不确定性，不涵盖重新训练或更换数据库的全部变化。", ""])
    if study == "semantic":
        lines.extend(["## 匹配置乱覆盖", "",
                      "匹配条件：同一疾病、完全相同的陈述数和去重PMID数、相同向量覆盖标记。五列措辞组成作为整体交换；不按标签分组。",
                      "训练置乱模型在原始测试属性上评价，检验训练时正确对应关系的增量；冻结模型评价时置乱用于检查依赖。", "",
                      "| 阶段 | 有陈述样本数 | 可交换样本数 | 实际改变五列的样本数 |", "|---|---:|---:|---:|"])
        for phase in ("training", "evaluation"):
            totals = {k: 0 for k in ("statement_rows", "exchangeable_rows", "semantic_changed_rows")}
            for report in reports:
                c = report["conditions"][condition_id(1.0)]
                entries = [v["permutation_audit"] for k, v in c["training"]["models"].items() if k.startswith("train_shuffle_")] if phase == "training" else c["evaluation_permutation_audits"].values()
                for entry in entries:
                    for k in totals:
                        totals[k] += entry[k]
            lines.append(f"| {phase}（含3次置乱重复） | {totals['statement_rows']} | {totals['exchangeable_rows']} | {totals['semantic_changed_rows']} |")
        lines.extend(["", "没有可交换对象及交换后内容相同的样本被如实保留，解释结果时结合实际交换覆盖。"])
    else:
        lines.extend(["训练关联采用嵌套保留集合；测试疾病、候选基因及原训练已知关联排除规则固定。每个比例重新划分构图／校准正例、构图、拟合PCA并训练。",
                      "公共文献资源保持固定，这项实验衡量关联标签稀疏下的排序，不是文献时间外预测。"])
    lines.extend(["", "## 输出", "",
                  "- all_metrics.csv：全部32项总体和子组指标。",
                  "- disease_metrics.csv.gz：逐疾病、逐折、逐条件、逐分支的全部32项指标。",
                  "- paired_cluster_intervals.csv：AP、MRR、P@1、R@10的配对差及疾病整组重采样区间。",
                  "- stratified_metrics.csv：按原训练关联数与文献向量覆盖分层的全部32项指标。",
                  "- runtime_and_memory.csv：共享特征构建、模型拟合与预测耗时及进程峰值内存。",
                  "", "共享构建时间不能对分支重复相加；RSS是工作进程生命周期峰值，包含共享文献和视图资源，不能解读为单个分类器独占内存。",
                  "基础输入加载未单独计时，不同并行负载下的耗时应分别解释。没有计算全局AUC/AUPR。",
                  "实验不根据测试表现选择模型、权重或稀疏比例，不修改原始结果、正式模型或论文。"])
    (output / "REPORT_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_json(output / "verification.json", {"contract_sha256": digest, "conditions": verified,
                "raw_summary_sha256": file_sha256(directory / "summary.json"),
                "bootstrap_seed": bootstrap_seed, "bootstrap_replicates": bootstrap_replicates,
                "statistical_unit": "disease cluster; preserve within-disease repeated fold records",
                "analysis_source_sha256": file_sha256(Path(__file__), source=True)})
    return output / "REPORT_zh.md"


def ROOT_PATH():
    return Path(__file__).resolve().parents[2]
