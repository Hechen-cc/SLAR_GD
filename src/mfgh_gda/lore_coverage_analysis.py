"""Export existing coverage evidence and analyze the separate PCA control."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import statistics

from .lore_coverage_control import (ROOT, VERSION, FULL, CONTROL, PRIMARY, block_metrics,
    digest, read_json, write_json, sha256, reference_records, inspect_source, validate_completed)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def coverage_group(value):
    return "0" if value == 0 else "(0,0.01]" if value <= .01 else "(0.01,0.1]" if value <= .1 else ">0.1"


def cluster_intervals(values, replicates, seed):
    """Disease-cluster resampling, with equal disease means then equal folds."""
    import numpy as np
    if not values or replicates < 2:
        raise ValueError("Require paired disease observations and at least two bootstrap replicates")
    diseases = sorted({d for f, d in values}); folds = sorted({f for f, d in values})
    di, fi = {d:i for i,d in enumerate(diseases)}, {f:i for i,f in enumerate(folds)}
    x = np.zeros((len(diseases), len(folds), len(PRIMARY)), dtype=np.float64)
    present = np.zeros(x.shape[:2], dtype=np.float64)
    for (f, d), vector in values.items():
        x[di[d], fi[f]] = vector; present[di[d], fi[f]] = 1
    point = (x.sum(axis=0)/present.sum(axis=0)[:, None]).mean(axis=0)
    rng = np.random.default_rng(seed)
    samples = []
    while sum(len(s) for s in samples) < replicates:
        n = min(32, replicates-sum(len(s) for s in samples))
        w = rng.multinomial(len(diseases), np.full(len(diseases), 1/len(diseases)), size=n).astype(np.float64)
        denominator = w@present; valid = (denominator > 0).all(axis=1)
        if not valid.any():
            raise ValueError("Too few disease clusters for a fold-aware bootstrap")
        numerator = (w[valid]@x.reshape(len(diseases), -1)).reshape(valid.sum(), len(folds), len(PRIMARY))
        samples.append((numerator/denominator[valid, :, None]).mean(axis=1))
    lower, upper = np.quantile(np.vstack(samples)[:replicates], [.025, .975], axis=0)
    return [{"metric": m, "mean_difference": float(point[i]), "CI95_low": float(lower[i]),
             "CI95_high": float(upper[i]), "unique_diseases": len(diseases), "folds": len(folds),
             "disease_fold_pairs": len(values), "bootstrap_replicates": replicates} for i,m in enumerate(PRIMARY)]


def existing_evidence(root, inspection, output):
    import numpy as np
    from scipy import sparse
    source = Path(inspection["source"])
    metadata = read_json(root/"data/processed/hergepred/metadata.json")
    nd = len(metadata["diseases"])
    with np.load(inspection["lookup"], allow_pickle=False) as payload:
        keys = payload["gene_index"].astype(np.int64)*nd+payload["disease_index"]
    matrix = sparse.load_npz(root/"data/processed/hergepred/association.npz").tocoo()
    known = matrix.row.astype(np.int64)*nd+matrix.col
    covered = int(np.isin(known, keys).sum())
    rows, strata, overall = [], defaultdict(list), defaultdict(list)
    for fold in range(1, 11):
        folder = source/f"fold_{fold:02d}"/"retain_100"
        references = reference_records(folder, fold)
        sums = defaultdict(lambda: defaultdict(float)); counts = defaultdict(int)
        for disease, settings in references.items():
            group = coverage_group(settings["full"]["metadata"]["vector_coverage"])
            for setting, record in settings.items():
                metrics = block_metrics(record)
                for metric in PRIMARY:
                    sums[setting, group][metric] += metrics[metric]
                    overall[fold, setting, metric].append(metrics[metric])
                counts[setting, group] += 1
        for (setting, group), metrics in sums.items():
            for metric, total in metrics.items():
                strata[setting, group, metric].append((fold, total/counts[setting, group], counts[setting, group]))
    order = ("0", "(0,0.01]", "(0.01,0.1]", ">0.1")
    for group in order:
        for setting in ("structure", "structure_lore", "full"):
            for metric in PRIMARY:
                observations = strata.get((setting, group, metric), [])
                if observations:
                    rows.append({"candidate_vector_coverage_group": group, "setting": setting, "metric": metric,
                                 "mean_of_fold_means": statistics.mean(x[1] for x in observations),
                                 "represented_folds": len(observations), "disease_fold_queries": sum(x[2] for x in observations)})
    write_csv(output/"existing_coverage_strata.csv", rows)
    general = []
    for setting in ("structure", "structure_lore", "full"):
        for metric in PRIMARY:
            values = [statistics.mean(overall[f, setting, metric]) for f in range(1, 11)]
            general.append({"setting": setting, "metric": metric, "mean": statistics.mean(values),
                            "sample_std": statistics.stdev(values)})
    write_csv(output/"existing_information_combinations.csv", general)
    audit = {"known_pairs": len(known), "all_lookup_pairs": len(keys), "known_pairs_with_vectors": covered,
             "known_pair_coverage": covered/len(known), "unlabelled_lookup_pairs": len(keys)-covered,
             "source_contract_sha256": inspection["source_contract_sha256"],
             "meaning": "Coverage among all benchmark known pairs; disease strata use coverage among each disease's complete filtered candidate list.",
             "global_coverage_and_disease_candidate_coverage_are_different_denominators": True,
             "strata_are_descriptive_not_randomized_coverage_interventions": True}
    write_json(output/"existing_coverage_audit.json", audit)
    return audit, general, rows


def analyze_control(directory, output, inspection, replicates, seed):
    directory = Path(directory)
    manifest, summary = read_json(directory/"manifest.json"), read_json(directory/"summary.json")
    contract_sha = manifest["contract_sha256"]
    if (manifest["contract"]["version"] != VERSION or manifest["contract"]["smoke"]
            or contract_sha != digest(manifest["contract"]) or not summary.get("official_tenfold_complete")
            or sorted(r["fold"] for r in summary["fold_reports"]) != list(range(1, 11))
            or summary["contract_sha256"] != contract_sha
            or manifest["contract"]["reference_source_files_sha256"] != inspection["source_files_sha256"]):
        raise ValueError("Analyze only a complete tenfold non-smoke control with the same frozen reference")
    paired, strata, disease_rows = {}, defaultdict(list), []
    for result in summary["fold_reports"]:
        fold = result["fold"]; folder = directory/f"fold_{fold:02d}"
        validate_completed(result, folder, contract_sha)
        if read_json(folder/"result.json") != result:
            raise ValueError("Root and fold control results differ")
        reference = reference_records(Path(inspection["source"])/f"fold_{fold:02d}"/"retain_100", fold)
        sums = {s: defaultdict(float) for s in (FULL, CONTROL)}; count = 0; seen = set()
        group_values = defaultdict(list)
        with (folder/"disease_ranks.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line); disease = row["disease"]
                if row["fold"] != fold or disease in seen or not row["structural_replay_exact"]:
                    raise ValueError("Duplicate/mismatched disease in control log")
                seen.add(disease)
                ref = reference[disease]["full"]
                if row["settings"][FULL] != {k:ref[k] for k in ("candidate_count", "positive_ranks")} or row["metadata"] != ref["metadata"]:
                    raise ValueError("Imported full-model ranks/strata differ from the original source")
                blocks = {s:block_metrics(row["settings"][s]) for s in (FULL, CONTROL)}
                group = coverage_group(row["metadata"]["vector_coverage"])
                for setting, metrics in blocks.items():
                    for metric, value in metrics.items(): sums[setting][metric] += value
                    group_values[setting, group].append(metrics)
                    disease_rows.append({"fold": fold, "disease": disease, "coverage_group": group,
                                         "setting": setting, **{m:metrics[m] for m in PRIMARY}})
                paired[fold, disease] = [blocks[FULL][m]-blocks[CONTROL][m] for m in PRIMARY]
                count += 1
        if seen != set(reference) or count != result["evaluated_diseases"]:
            raise ValueError("Control does not cover the full original query population")
        for setting in (FULL, CONTROL):
            for metric, total in sums[setting].items():
                if abs(total/count-result["macro"][setting][metric]) > 2e-12:
                    raise ValueError("Saved control macro metrics differ from their positive ranks")
        for (setting, group), values in group_values.items():
            for metric in PRIMARY:
                strata[setting, group, metric].append((statistics.mean(x[metric] for x in values), len(values)))
    for setting in (FULL, CONTROL):
        for metric in PRIMARY:
            values = [r["macro"][setting][metric] for r in sorted(summary["fold_reports"], key=lambda r:r["fold"])]
            saved = summary["summary"][setting][metric]
            if (saved["fold_values"] != values or abs(saved["mean"]-statistics.mean(values)) > 2e-12
                    or abs(saved["std"]-statistics.stdev(values)) > 2e-12):
                raise ValueError("Control summary no longer reproduces its fold-level values")
    intervals = cluster_intervals(paired, replicates, seed)
    for row in intervals:
        expected = summary["full_minus_control"][row["metric"]]["mean"]
        if abs(row["mean_difference"]-expected) > 2e-12:
            raise ValueError("Disease-cluster contrast does not reproduce the equal-fold point estimate")
    write_csv(output/"paired_cluster_intervals.csv", intervals)
    write_csv(output/"control_disease_metrics.csv", disease_rows)
    write_csv(output/"control_coverage_strata.csv", ({"setting":s, "coverage_group":g, "metric":m,
              "mean_of_fold_means":statistics.mean(v[0] for v in values), "represented_folds":len(values),
              "disease_fold_queries":sum(v[1] for v in values)} for (s,g,m),values in strata.items()))
    return summary, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT/"results/rank256_sparsity_study")
    parser.add_argument("--control-dir", type=Path, default=ROOT/"results/rank256_pca_coverage_control")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"output/analysis/rank256_pca_coverage_control")
    parser.add_argument("--existing-only", action="store_true", help="Export completed old coverage/ablation evidence before running 81")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "4"
    try:
        output = args.output_dir.resolve()
        if not output.is_relative_to((ROOT/"output/analysis").resolve()) or output == (ROOT/"output/analysis").resolve():
            raise ValueError("Use a dedicated output directory under output/analysis")
        inspection = inspect_source(ROOT, args.source_dir, ROOT/"data/processed/lore/pair_embedding_lookup.npz",
                                    ROOT/"data/processed/lore/sirer_statement_cache.npz")
        identity = {"source_files_sha256": inspection["source_files_sha256"], "existing_only": args.existing_only,
                    "control_summary_sha256": None if args.existing_only else sha256(args.control_dir/"summary.json"),
                    "bootstrap_replicates": args.bootstrap_replicates}
        marker = output/"analysis_identity.json"
        if output.exists() and any(output.iterdir()):
            if not marker.is_file() or read_json(marker) != identity:
                raise ValueError("Preserve existing analysis and choose a new --output-dir")
        output.mkdir(parents=True, exist_ok=True); write_json(marker, identity)
        audit, overall, rows = existing_evidence(ROOT, inspection, output)
        lines = ["# 文献覆盖与PCA语义对照", "", "## 原正式资源与已有实验", "",
                 f"已知关联覆盖：{audit['known_pairs_with_vectors']:,}/{audit['known_pairs']:,}（{audit['known_pair_coverage']:.4%}）；"
                 f"查找表共{audit['all_lookup_pairs']:,}个候选对，另含{audit['unlabelled_lookup_pairs']:,}个未标注候选。", "",
                 "下面分层依据每个疾病过滤后候选列表中可用向量的比例，与全部已知关联覆盖率的分母不同。", "",
                 "| 候选向量覆盖率 | 结构AP | 结构＋文献向量AP | 完整AP |", "|---|---:|---:|---:|"]
        for group in ("0", "(0,0.01]", "(0.01,0.1]", ">0.1"):
            values = {r["setting"]:r["mean_of_fold_means"] for r in rows if r["metric"] == "AP" and r["candidate_vector_coverage_group"] == group}
            lines.append(f"| {group} | "+" | ".join(f"{values[s]:.6f}" for s in ("structure", "structure_lore", "full"))+" |")
        lines += ["", "各覆盖组的疾病组成不同，组内比较使用同一批查询；不把组间绝对AP差解释为覆盖率的因果作用。", ""]
        if args.existing_only:
            lines += ["## 新对照状态", "", "尚未运行81，未产生新对照指标。已有结果不等于已经证明16维PCA在覆盖标记之外的独立增量。"]
        else:
            summary, intervals = analyze_control(args.control_dir, output, inspection, args.bootstrap_replicates, 20261109)
            lines += ["## 新对照结果", "", "仅删除原第6–21列PCA，保留第0–5列结构和第22–29列覆盖/陈述属性。完整模型沿用原排名；新训练14列对照。", "",
                      "| 指标 | 完整模型 | 去PCA保留覆盖标记 | 完整减对照 | 95%疾病整组区间 |", "|---|---:|---:|---:|---|"]
            for row in intervals:
                m = row["metric"]
                lines.append(f"| {m} | {summary['summary'][FULL][m]['mean']:.6f} | {summary['summary'][CONTROL][m]['mean']:.6f} | "
                             f"{row['mean_difference']:+.6f} | [{row['CI95_low']:+.6f}, {row['CI95_high']:+.6f}] |")
            ap = next(r for r in intervals if r["metric"] == "AP")
            if ap["CI95_low"] > 0:
                finding = "AP配对差的疾病整组区间位于零以上，支持PCA语义表示在现有覆盖标记和陈述属性之外的条件增量。"
            elif ap["CI95_high"] < 0:
                finding = "AP配对差的疾病整组区间位于零以下，本次对照更有利于去PCA分支；这不自动把测试集较高分支变成新主模型。"
            else:
                finding = "AP配对差的疾病整组区间包含零，本次未建立PCA表示的明确独立总体增量，也不据此宣称两个模型等效。"
            lines += ["", finding, "", "区间描述同一基准中的疾病抽样不确定性，不涵盖新语料或重新训练种子的全部变化。其他五项指标分别呈现，AP为本轮主要判读指标。"]
        lines += ["", "原文献资源、模型、既有指标和论文均未修改；本报告不会自动更新论文或选取新主模型。"]
        (output/"REPORT_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        print(f"verified_report={output/'REPORT_zh.md'}", flush=True)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Coverage analysis stopped: {exc}\n")


if __name__ == "__main__":
    main()
