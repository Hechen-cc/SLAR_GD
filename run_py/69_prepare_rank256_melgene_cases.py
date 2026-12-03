"""准备新版三癌种案例材料；只读正式排名，不训练、不重算交叉验证。

先运行 59_export_rank256_sirer.py 生成新版全数据排名，再运行本入口。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mfgh_gda.rank256_case_study import CASES, extract_case_inputs, sha256, write_tsv

DEFAULT_RANKING = ROOT / "results/rank256_final_unknown_rankings"
DEFAULT_OUTPUT = ROOT / "results/rank256_melgene_case_study"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking-dir", type=Path, default=DEFAULT_RANKING)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed/hergepred")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check-only", action="store_true", help="仅列出输入状态，不写入结果")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.check_only:
        for name in ("metadata.json", "scores.npy", "ranks.npy", "completed.npy"):
            path = args.ranking_dir / name
            print(f"{'PRESENT' if path.is_file() else 'MISSING'} {path}")
        print("本入口不训练模型；缺少正式排名时先运行 59_export_rank256_sirer.py。")
        return
    if not (args.ranking_dir / "metadata.json").is_file():
        raise SystemExit(
            "缺少新版正式全数据排名。请先运行：\n"
            "python -u run_py/59_export_rank256_sirer.py --threads 4 --seed 20260826\n"
            "现有旧版案例不能用于替代；本入口没有启动任何训练。"
        )
    inputs = extract_case_inputs(args.ranking_dir, args.processed_dir)
    output = args.output_dir.resolve()
    results_root = (ROOT / "results").resolve()
    if output == results_root or not output.is_relative_to(results_root):
        raise SystemExit("--output-dir 必须是项目 results/ 下的独立目录")
    if output.name.startswith("final_sirer") or output == args.ranking_dir.resolve():
        raise SystemExit("不能覆盖旧版案例或原始排名")
    manifest_path = output / "case_input_manifest.json"
    if output.exists() and any(output.iterdir()):
        if not manifest_path.is_file():
            raise SystemExit("输出目录非空但没有案例清单，请选择新的 --output-dir")
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        keys = ("model_version", "ranking_metadata_sha256", "association_sha256", "cases")
        if any(saved[key] != inputs.manifest[key] for key in keys):
            raise SystemExit("现有案例的来源与当前排名不同，请选择新的 --output-dir")
        for relpath, expected in saved["frozen_inputs_sha256"].items():
            if sha256(output / relpath) != expected:
                raise SystemExit(f"冻结的案例输入被改动，请先核对：{relpath}")
        print(f"案例已准备完成，保留已有证据核查及网站导出文件：{output}")
        return
    output.mkdir(parents=True, exist_ok=True)
    folder = output / "inputs"
    folder.mkdir(exist_ok=True)
    write_tsv(folder / "three_cancer_top20.tsv", inputs.rows)
    for case_name, _, _ in CASES:
        selected = [r["gene_symbol"] for r in inputs.rows if r["case_name"] == case_name]
        (folder / f"{case_name}_top20.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")
        (folder / f"{case_name}_background.txt").write_text(
            "\n".join(inputs.backgrounds[case_name]) + "\n", encoding="utf-8")
    frozen = sorted(folder.iterdir())
    inputs.manifest["frozen_inputs_sha256"] = {
        path.relative_to(output).as_posix(): sha256(path) for path in frozen
    }
    review = [{**row, "review_status": "pending", "malacards_member": "",
               "malacards_elite": "", "malacards_url": "", "malacards_access_date": "",
               "cosmic_cgc_member": "", "cosmic_cgc_version": "", "cosmic_cgc_source": "",
               "direct_disease_gene_evidence": "", "pmid_or_doi": "",
               "evidence_source_url": "", "evidence_summary": "",
               "evidence_publication_date": "", "lore_source_overlap": "not_checked",
               "review_notes": ""} for row in inputs.rows]
    write_tsv(output / "evidence_review.tsv", review)
    web = output / "website_exports"
    web.mkdir(exist_ok=True)
    kegg_settings = {
        "status": "pending_website_export", "tool": "ShinyGO", "tool_version": "",
        "export_date": "", "species": "Homo sapiens (9606)", "database": "KEGG",
        "background_file": "inputs/lung_cancer_background.txt",
        "background_file_sha256": sha256(folder / "lung_cancer_background.txt"),
        "background_recognized_gene_count": None, "query_recognized_gene_count": None,
        "gene_mapping_notes": "", "pathway_size_min": 2, "pathway_size_max": 2000,
        "fdr_cutoff": .05, "display_selection": "ascending FDR; at most 20 significant terms",
        "remove_redundancy": False, "gene_count_pathway_database": False,
        "symbol_aliases": {}, "raw_csv_filename": "lung_cancer_kegg_all.csv",
        "note": "本项目补充固定的设置，并非 MELGene 未公开参数的复现。",
    }
    (web / "lung_kegg_settings.json").write_text(
        json.dumps(kegg_settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(inputs.manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(f"已核对并冻结新版三癌种 Top-20，共 {len(inputs.rows)} 对：{output}")
    print(f"肺癌 ShinyGO 输入：{folder / 'lung_cancer_top20.txt'}")
    print(f"ShinyGO 自定义背景：{folder / 'lung_cancer_background.txt'}")
    print("请按 docs/CASE_STUDY_MELGENE_RANK256.md 导出完整 KEGG 表。")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
