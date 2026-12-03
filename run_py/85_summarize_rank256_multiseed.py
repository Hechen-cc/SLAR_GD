"""Verify and summarize 84 outputs without fitting or model inference."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))


def main():
    from mfgh_gda.ndcg_postprocess import read_json
    from mfgh_gda.sirer_parameter_sensitivity import contract_digest
    from mfgh_gda.rank256_multiseed import summarize,VERSION,METRICS
    from mfgh_gda.rank256_paired_statistics import write_csv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",type=Path,default=ROOT/"results/rank256_multiseed")
    args = parser.parse_args()
    source = args.source_dir.resolve()
    manifest = read_json(source/"manifest.json")
    c = manifest["contract"]
    if c.get("version") != VERSION or manifest.get("contract_sha256") != contract_digest(c):
        parser.error("Experiment manifest has changed")
    result = summarize(source,manifest["contract_sha256"],c["seeds"],manifest["folds_requested"],c["smoke"])
    if result["status"] != "complete":
        parser.error(f"Incomplete: {result['seed_folds_completed']}/{result['seed_folds_requested']}; retain all checkpoints and continue 84")
    rows = []
    for r in result["seed_stability"]:
        rows.append({k:v for k,v in r.items() if k != "seed_means"})
    write_csv(source/"seed_stability.csv",rows)
    rows = []
    for r in result["contrasts"]:
        rows.append({k:v for k,v in r.items() if k not in ("per_seed_delta","seed_averaged_fold_differences")})
    write_csv(source/"paired_seed_contrasts.csv",rows)
    lines = ["# 最终模型多随机种子稳定性", "", f"种子：{', '.join(map(str,c['seeds']))}；每种子{manifest['folds_requested']}折。",
             "", "|配置|AP（种子均值±标准差）|NDCG@10（种子均值±标准差）|", "|---|---:|---:|"]
    index = {(r["setting"],r["metric"]):r for r in result["seed_stability"]}
    for setting,label in (("full","完整模型"),("without_statements","删除陈述属性"),("without_pca_keep_coverage","删除语义PCA、保留覆盖标记")):
        a,b = index[setting,"AP"],index[setting,"NDCG@10"]
        lines.append(f"|{label}|{a['mean_across_seed_means']:.6f} ± {a['seed_std']:.6f}|{b['mean_across_seed_means']:.6f} ± {b['seed_std']:.6f}|")
    lines += ["", "|完整模型减对照|指标|平均差|各随机种子的平均差|正差种子数|", "|---|---|---:|---|---:|"]
    for r in result["contrasts"]:
        if r["metric"] in ("AP","NDCG@10"):
            deltas = ", ".join(f"{v:+.6f}" for v in r["per_seed_delta"])
            lines.append(f"|{r['control']}|{r['metric']}|{r['full_minus_control']:+.6f}|{deltas}|{r['positive_seed_means']}/{len(c['seeds'])}|")
    lines += ["", "每个种子内部先按疾病平均，再等权平均各折。种子标准差来自各种子的十折均值；同一折上的三个种子不被当成三个独立数据划分。",
              "", "所有种子和配置均保留。主比较表原始运行不替换，不按测试结果选择最优种子。每折的PCA、校准样本、分类器和正例名次均在相应目录内；复用种子的原模型仍保存在原来源目录，清单记录其来源。"]
    if c["smoke"]:
        lines += ["", "本目录是冒烟测试，不属于正式实验。"]
    (source/"REPORT_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"verified_report={source/'REPORT_zh.md'}")


if __name__ == "__main__":
    main()
