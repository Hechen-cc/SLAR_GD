"""Paired analysis of saved final-model and KDGene outcomes. No model inference."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import tarfile

from .ndcg_postprocess import read_json, sha256, reference_metrics, ndcg_from_positive_ranks

ROOT = Path(__file__).resolve().parents[2]
VERSION = "rank256-paired-statistics-v1"
METRICS = ("AP", "NDCG@10")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def holm_adjust(pvalues):
    import numpy as np
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(p, kind="stable")
    corrected = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty_like(p)
    result[order] = corrected
    return result.tolist()


def paired_cluster_statistics(values, *, replicates=10000, seed=20261110):
    """Keep every fold of a disease together; weight folds equally.

    Confidence intervals resample disease clusters. The two-sided Monte Carlo
    sign-flip test flips all fold-specific differences of a disease together.
    The test assumes sign exchangeability of disease-cluster paired contrasts.
    Neither analysis treats the ten overlapping training sets as independent.
    """
    import numpy as np
    if not values or replicates < 100:
        raise ValueError("Need paired observations and >=100 replicates")
    diseases = sorted({d for f, d in values})
    folds = sorted({f for f, d in values})
    di, fi = {v:i for i,v in enumerate(diseases)}, {v:i for i,v in enumerate(folds)}
    x = np.zeros((len(diseases), len(folds), len(METRICS)), dtype=float)
    present = np.zeros(x.shape[:2])
    for (f, d), delta in values.items():
        if len(delta) != len(METRICS) or not np.isfinite(delta).all():
            raise ValueError("Invalid paired metric vector")
        x[di[d], fi[f]] = delta
        present[di[d], fi[f]] = 1
    n = present.sum(axis=0)
    point = (x.sum(axis=0) / n[:, None]).mean(axis=0)
    rng = np.random.default_rng(seed)
    samples, done, attempts = [], 0, 0
    while done < replicates:
        count = min(32, replicates-done)
        weights = rng.multinomial(len(diseases), np.full(len(diseases), 1/len(diseases)), size=count).astype(float)
        denominator = weights @ present
        valid = (denominator > 0).all(axis=1)
        numerator = (weights[valid] @ x.reshape(len(diseases), -1)).reshape(valid.sum(), len(folds), len(METRICS))
        samples.append((numerator / denominator[valid, :, None]).mean(axis=1))
        done += int(valid.sum())
        attempts += count
        if attempts > 100 * replicates:
            raise ValueError("Too few disease clusters to represent every fold")
    lower, upper = np.quantile(np.vstack(samples), [.025, .975], axis=0)
    # A disease has one sign even when it appears in several test folds.
    contributions = (x / n[None, :, None]).sum(axis=1) / len(folds)
    extreme = np.zeros(len(METRICS), dtype=int)
    for begin in range(0, replicates, 64):
        size = min(64, replicates-begin)
        signs = (2*rng.integers(0, 2, (size, len(diseases)))-1).astype(float)
        null = signs @ contributions
        extreme += (np.abs(null) >= np.abs(point)[None, :]-1e-15).sum(axis=0)
    p = (extreme+1)/(replicates+1)
    adjusted = holm_adjust(p)
    return [{"metric": metric, "mean_difference": float(point[i]),
             "CI95_low": float(lower[i]), "CI95_high": float(upper[i]),
             "cluster_signflip_p_two_sided": float(p[i]), "holm_p_two_metrics": adjusted[i],
             "unique_diseases": len(diseases), "disease_fold_pairs": len(values),
             "folds": len(folds), "replicates": replicates,
             "folds_positive": int(((x.sum(axis=0)/n[:, None])[:, i] > 0).sum())}
            for i, metric in enumerate(METRICS)]


def load_rank_rows(path, fold, *, setting=None):
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if setting is not None and row.get("setting") != setting:
                continue
            d = row["disease"]
            if row.get("fold") != fold or type(d) is not int or d < 0 or d in rows:
                raise ValueError(f"Duplicate/invalid query identity: {path}")
            reference_metrics(row)  # Validate all positive ranks, not only top ten.
            rows[d] = row
    if not rows:
        raise ValueError(f"No matching rank records: {path}")
    return rows


def extract_kdgene_ranks(archive, cache):
    """Copy a fixed whitelist from an archive; never unpack model weights."""
    archive, cache = Path(archive), Path(cache)
    prefix = "results/ndcg_newrun_kdgene/"
    names = {prefix+"manifest.json", prefix+"kdgene/summary.json"}
    for fold in range(1, 11):
        names.update(prefix+f"kdgene/fold_{fold:02d}/"+n for n in ("disease_ranks.jsonl", "result.json"))
    if all((cache/n).is_file() for n in names):
        return cache/prefix/"kdgene"
    if not archive.is_file():
        raise FileNotFoundError(f"Need KDGene NDCG rank archive or --kdgene-ndcg-dir: {archive}")
    print("reading_archive_saved_ranks_only no_training_or_prediction", flush=True)
    found = set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = member.name.removeprefix("./")
            if name not in names:
                continue
            if not member.isfile() or member.size > 100_000_000 or name in found:
                raise ValueError("Invalid or duplicate whitelisted archive member")
            dest = cache/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_suffix(dest.suffix+".tmp")
            with tar.extractfile(member) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)
            temporary.replace(dest)
            found.add(name)
            if name.endswith("disease_ranks.jsonl"):
                print(f"saved_rank_logs={sum(n.endswith('disease_ranks.jsonl') for n in found)}/10", flush=True)
            if found == names:
                break
    if found != names:
        raise ValueError(f"Archive missing required saved ranks: {sorted(names-found)}")
    return cache/prefix/"kdgene"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-dir", type=Path, default=ROOT/"results/ndcg_tree_layered")
    parser.add_argument("--kdgene-ap", type=Path, default=ROOT/"results/baselines/legacy/kdgene.json")
    parser.add_argument("--kdgene-ndcg-dir", type=Path, default=ROOT/"results/ndcg_newrun_kdgene/kdgene")
    parser.add_argument("--ndcg-archive", type=Path, default=ROOT/"ndcg77_autodl_completed_20261102.tar.gz")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"output/analysis/rank256_paired_statistics")
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT/"output/analysis"):
        parser.error("Use a dedicated output/analysis/ subdirectory")
    output.mkdir(parents=True, exist_ok=True)
    baseline_dir = args.kdgene_ndcg_dir or extract_kdgene_ranks(args.ndcg_archive, output/"source_cache")
    main_summary, old = read_json(args.main_dir/"summary.json"), read_json(args.kdgene_ap)
    nd_summary = read_json(baseline_dir/"summary.json")
    if (nd_summary.get("status") != "complete" or nd_summary.get("folds_completed") != 10
            or nd_summary.get("pair_with_original_metrics") is not False):
        raise ValueError("Need the complete separate KDGene NDCG run")
    if (old.get("model") != "kdgene" or old.get("folds_completed") != 10
            or len(old.get("fold_reports", [])) != 10):
        raise ValueError("Need the original completed KDGene tenfold AP archive")
    old_folds = {r["fold"]: r for r in old["fold_reports"]}
    if sorted(old_folds) != list(range(1, 11)):
        raise ValueError("Repeated/missing original baseline fold")
    paired, disease_rows, provenance, fold_rows = {}, [], {}, []
    for fold in range(1, 11):
        main_path = args.main_dir/f"fold_{fold:02d}/disease_ranks.jsonl"
        main = load_rank_rows(main_path, fold, setting="anchor")
        nd_path = baseline_dir/f"fold_{fold:02d}/disease_ranks.jsonl"
        nd_result = read_json(nd_path.parent/"result.json")
        if (nd_result.get("status") != "complete" or nd_result.get("fold") != fold
                or nd_result.get("ranks_sha256") != sha256(nd_path)
                or nd_result.get("pair_with_original_metrics") is not False):
            raise ValueError("KDGene NDCG rank archive has changed or has incorrect run provenance")
        baseline_nd = load_rank_rows(nd_path, fold, setting="kdgene")
        ap_records = old_folds[fold]["per_disease"]
        baseline_ap = {r["disease_index"]: r for r in ap_records}
        if len(baseline_ap) != len(ap_records) or set(main) != set(baseline_ap) or set(main) != set(baseline_nd):
            raise ValueError("Unpaired disease populations")
        sums = defaultdict(list)
        for disease in sorted(main):
            row, other, nd = main[disease], baseline_ap[disease], baseline_nd[disease]
            if (row["candidate_count"] != other["candidate_count"] or row["candidate_count"] != nd["candidate_count"]
                    or len(row["positive_ranks"]) != other["relevant_count"]
                    or set(row["positive_ranks"]) != set(nd["positive_ranks"])):
                raise ValueError("Candidate/positive sets differ across matched sources")
            a = reference_metrics(row)["AP"]
            b = float(other["AP"])  # Retain AP from its original run.
            c = ndcg_from_positive_ranks(row["candidate_count"], row["positive_ranks"])["NDCG@10"]
            d = ndcg_from_positive_ranks(nd["candidate_count"], nd["positive_ranks"])["NDCG@10"]
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (a,b,c,d)):
                raise ValueError("Invalid metric value")
            paired[fold, disease] = (a-b, c-d)
            for metric, full, baseline in (("AP",a,b),("NDCG@10",c,d)):
                sums[metric, "full"].append(full)
                sums[metric, "kdgene"].append(baseline)
                disease_rows.append({"fold": fold, "disease_index": disease, "metric": metric,
                                     "full": full, "kdgene": baseline, "difference": full-baseline})
        for metric in METRICS:
            a, b = (math.fsum(sums[metric, k])/len(main) for k in ("full", "kdgene"))
            main_expected = main_summary["summary"]["anchor"][metric]["fold_values"][fold-1]
            baseline_expected = (old_folds[fold]["macro"]["AP"] if metric == "AP" else nd_result["macro"]["kdgene"][metric])
            if abs(a-main_expected) > 2e-12 or abs(b-baseline_expected) > 2e-12:
                raise ValueError(f"Saved ranks/per-disease values disagree with source summary: fold={fold}, {metric}")
            fold_rows.append({"fold": fold, "metric": metric, "full": a, "kdgene": b, "difference": a-b,
                              "diseases": len(main)})
        provenance[str(main_path.relative_to(ROOT))] = sha256(main_path)
        provenance[str(nd_path)] = sha256(nd_path)
        print(f"paired_fold={fold}/10 diseases={len(main)}", flush=True)
    # Independently check the NDCG summary's ordering and aggregate.
    actual = [r["kdgene"] for r in fold_rows if r["metric"] == "NDCG@10"]
    expected = nd_summary["summary"]["kdgene"]["NDCG@10"]["fold_values"]
    if len(expected) != 10 or any(abs(a-b) > 2e-12 for a,b in zip(actual, expected)):
        raise ValueError("NDCG summary fold order differs from the saved ranks")
    provenance[str(args.kdgene_ap)] = sha256(args.kdgene_ap)
    provenance[str(args.main_dir/"summary.json")] = sha256(args.main_dir/"summary.json")
    with threadpool_limits(limits=4):
        statistics = paired_cluster_statistics(paired, replicates=args.replicates, seed=args.seed)
    result = {"version": VERSION, "status": "complete", "comparison": "full_minus_KDGene",
              "metrics": statistics, "source_files_sha256": provenance,
              "AP_source": "Original per-disease baseline AP and final full-model frozen ranks",
              "NDCG_source": "Final full-model frozen ranks and separate authorized KDGene NDCG retraining run",
              "original_metrics_modified": False, "training_performed": False, "inference_performed": False,
              "estimator": "Equal fold means of paired disease scores; disease is the resampling/sign-flip cluster",
              "inference_scope": "Conditional on saved fitted models, candidate lists and benchmark; not training-seed variability",
              "pvalue_assumption": "Two-sided disease-cluster sign exchangeability; Holm adjustment across AP and NDCG@10",
              "seed": args.seed, "folds": fold_rows}
    write_json(output/"paired_statistics.json", result)
    write_csv(output/"paired_disease_differences.csv", disease_rows)
    write_csv(output/"paired_fold_differences.csv", fold_rows)
    write_csv(output/"paired_statistics.csv", statistics)
    lines = ["# 最终模型与 KDGene 的配对统计", "", "原始指标、模型及论文未修改。本分析读取已保存的逐疾病结果，不训练、不预测。", "",
             "|指标|完整模型减 KDGene|疾病聚类自助法95%区间|优于基线折数|Holm校正P值|", "|---|---:|---:|---:|---:|"]
    for r in statistics:
        lines.append(f"|{r['metric']}|{r['mean_difference']:.8f}|[{r['CI95_low']:.8f}, {r['CI95_high']:.8f}]|{r['folds_positive']}/10|{r['holm_p_two_metrics']:.6g}|")
    lines += ["", f"自助抽样与双侧符号置换各{args.replicates:,}次；同一疾病的各折记录一起抽取或翻转，折内按疾病平均，再等权平均十折。两项指标的P值一起做Holm校正。",
              "", "AP保留KDGene原运行的逐疾病值。NDCG@10读取后续单独重训运行的正例名次；两项指标分别对应各自来源，不合并成同一次运行。",
              "", "区间描述当前冻结结果上的疾病抽样变异。训练随机性由84号多种子实验另行评估。"]
    (output/"REPORT_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"saved={output/'REPORT_zh.md'}", flush=True)
