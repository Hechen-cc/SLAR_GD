"""导入完整MalaCards星号集，更新注释与图；不拟合、不计算网络或抽样。"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "manuscript/figures"))
from mfgh_gda.malacards_html import read_saved_gene_page, resolve_elite_flags
from mfgh_gda.rank256_case_materials import read_malacards
from mfgh_gda.rank256_case_study import sha256, write_tsv

CASE = ROOT / "results/rank256_melgene_case_study"
SOURCE = ROOT / "output/analysis/20261029_rank256_case_materials"
OUT = ROOT / "output/analysis/20261029_rank256_elite_completed"


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h, delimiter="\t"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def archive_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and source.read_bytes() != target.read_bytes():
        raise ValueError(f"原始存档已存在不同内容：{target}")
    if not target.exists():
        shutil.copy2(source, target)


def backup_once(path):
    target = OUT / "backups" / path.relative_to(ROOT)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(path, target)


def run(args):
    sources = {"lung_cancer": [args.lung_html, args.lung_page2_html],
               "gastric_cancer": [args.gastric_html], "liver_cancer": [args.liver_html]}
    slugs = {"lung_cancer": "lung_cancer", "gastric_cancer": "gastric_cancer",
             "liver_cancer": "hepatocellular_carcinoma"}
    original = json.loads((SOURCE / "material_import_manifest.json").read_text(encoding="utf-8"))
    annotations = read_tsv(SOURCE / "three_cancer_database_annotations.tsv")
    review = read_tsv(CASE / "evidence_review.tsv")
    frozen = json.loads((CASE / "case_input_manifest.json").read_text(encoding="utf-8"))
    for relative, expected in frozen["frozen_inputs_sha256"].items():
        if sha256(CASE / relative) != expected:
            raise ValueError(f"冻结候选输入改变：{relative}")
    pages, flags, details = {}, {}, {}
    for key, files in sources.items():
        pages[key] = [read_saved_gene_page(p) for p in files]
        csv_rows, _ = read_malacards(ROOT / "data/raw/malacards" / (slugs[key] + "_user_export.csv"))
        flags[key], details[key] = resolve_elite_flags(pages[key], csv_rows)
        if details[key]["card_path"] != "/card/" + slugs[key]:
            raise ValueError("网页癌种与指定案例不匹配")
    OUT.mkdir(parents=True, exist_ok=True)
    combined = "".join(sha256(p) for files in sources.values() for p in files)
    import hashlib
    raw = ROOT / "data/raw/malacards" / ("user_html_complete_20261029_" + hashlib.sha256(combined.encode()).hexdigest()[:12])
    archived = {}
    for key, files in sources.items():
        archived[key] = []
        for source in files:
            target = raw / source.name
            archive_file(source, target)
            resource = source.with_name(source.stem + "_files")
            resource_records = []
            if resource.is_dir():
                for file in resource.rglob("*"):
                    if file.is_symlink():
                        raise ValueError("网页资源目录不接受符号链接")
                    if file.is_file():
                        destination = raw / resource.name / file.relative_to(resource)
                        archive_file(file, destination)
                        resource_records.append({"path": str(destination.relative_to(ROOT)), "sha256": sha256(destination)})
            archived[key].append({"provided_path": str(source), "archived_path": str(target.relative_to(ROOT)),
                                  "sha256": sha256(target), "resources": resource_records})
    full_flags = [{"case_name": key, "gene_symbol": gene, "malacards_elite": value}
                  for key, index in flags.items() for gene, value in sorted(index.items())]
    write_tsv(OUT / "all_gene_elite_flags.tsv", full_flags)
    elite_manifest_path = OUT / "elite_annotation_manifest.json"
    for row in annotations:
        key, symbol = row["case_name"], row["malacards_symbol"]
        value = flags[key].get(symbol, 0)
        if row.get("malacards_elite", "") not in ("", str(value)):
            raise ValueError(f"既有星号与网页冲突：{row['gene_symbol']}")
        row.update({"malacards_elite": str(value), "elite_status": "verified_complete_html",
                    "malacards_elite_source": str(elite_manifest_path.relative_to(ROOT)),
                    "elite_annotation_method": "explicit_html_star" if value else
                        "absent_from_complete_elite_set" if symbol else "not_in_full_malacards_csv"})
    indexed = {(r["case_name"], r["gene_symbol"]): r for r in annotations}
    for row in review:
        source = indexed[(row["case_name"], row["gene_symbol"])]
        if row["rank"] != source["rank"] or row["score"] != source["score"]:
            raise ValueError("证据表与冻结候选名次/分数不同")
        for field in ("malacards_elite", "elite_status", "malacards_elite_source", "elite_annotation_method"):
            row[field] = source[field]
        row["review_notes"] = row["review_notes"].replace("Elite not verified.", "Elite verified against complete saved HTML star set.")
    for path in (SOURCE / "three_cancer_database_annotations.tsv", SOURCE / "material_import_manifest.json",
                 CASE / "evidence_review.tsv", ROOT / "output/pdf/rank256_case_study/lung_case_abc.pdf",
                 ROOT / "output/pdf/rank256_case_study/lung_case_abc.png",
                 ROOT / "manuscript/figures/lung_rank256_case_abc.pdf"):
        backup_once(path)
    for path in (ROOT / "output/manuscript/20261029_case_study").iterdir():
        if path.is_file():
            backup_once(path)
    write_tsv(SOURCE / "three_cancer_database_annotations.tsv", annotations)
    write_tsv(CASE / "evidence_review.tsv", review)
    for key in flags:
        subset = [r for r in annotations if r["case_name"] == key]
        details[key]["candidate_elite_symbols"] = [r["gene_symbol"] for r in subset if r["malacards_elite"] == "1"]
        details[key]["candidate_elite_count"] = len(details[key]["candidate_elite_symbols"])
        original["cases"][key].update({"elite_status": "verified_complete_html",
                                       "elite_members": details[key]["candidate_elite_count"]})
    network = CASE / "lung_network"
    preserved = [network / name for name in ("summary.json", "nodes.tsv", "edges.tsv", "functional_400_null_samples.npz",
                 "figure_layout.json", "figure_panels/lung_network.pdf", "figure_panels/lung_permutation.pdf")]
    preserved += [SOURCE / "lung_kegg_top20.csv", SOURCE / "lung_kegg_panel.pdf"]
    before = {str(p.relative_to(ROOT)): sha256(p) for p in preserved}
    nodes, edges = read_tsv(network / "nodes.tsv"), read_tsv(network / "edges.tsv")
    for row in nodes:
        row["malacards_elite"] = str(flags["lung_cancer"].get(row["malacards_symbol"], 0))
        row["elite_status"] = "verified_complete_html"
    write_tsv(OUT / "lung_network_nodes_elite.tsv", nodes)
    import matplotlib.pyplot as plt
    import build_lung_malacards_network as style
    # The historical renderer's field name is retained only in an in-memory
    # adapter. Values come directly from the now-complete HTML star set.
    drawing_nodes = [dict(r, elite_evidence_reconstructed=r["malacards_elite"] == "1") for r in nodes]
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    figure, ax = plt.subplots(figsize=(4.05, 4.12))
    positions = style.draw_main(ax, drawing_nodes, [(e["gene1"], e["gene2"]) for e in edges], font_scale=.80, legend_fontsize=6.7)
    figure.subplots_adjust(left=.02, right=.98, top=.98, bottom=.13)
    old_positions = json.loads((network / "figure_layout.json").read_text(encoding="utf-8"))["coordinates"]
    if positions != old_positions:
        raise ValueError("加入星号后不应改变原有网络节点坐标")
    panel_b = OUT / "lung_network_elite.pdf"
    figure.savefig(panel_b, bbox_inches="tight", pad_inches=.10)
    plt.close(figure)
    spec = importlib.util.spec_from_file_location("rank256_material_composite", ROOT / "run_py/71_import_rank256_case_materials.py")
    compositor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compositor)
    destination = ROOT / "output/pdf/rank256_case_study/lung_case_abc.pdf"
    compositor.composite([SOURCE / "lung_kegg_panel.pdf", panel_b, network / "figure_panels/lung_permutation.pdf"], destination, args.pdftoppm)
    for relative, expected in before.items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"只补星号时不应修改已有分析：{relative}")
    original["pending"] = [item for item in original["pending"] if item != "verified MalaCards Elite flags"]
    original["elite_annotation_manifest"] = str(elite_manifest_path.relative_to(ROOT))
    original["figure"].update({"sha256": sha256(destination), "elite_outlines": "verified_complete_html",
        "panels_b_c_reused_from_verified_new_model": False,
        "network_results_reused_without_recomputation": True,
        "network_panel_redrawn_for_verified_elite": str(panel_b.relative_to(ROOT)),
        "network_panel_redrawn_sha256": sha256(panel_b), "permutation_panel_reused_unchanged": True})
    write_json(SOURCE / "material_import_manifest.json", original)
    info = {"model_version": frozen["model_version"], "status": "complete_html_elite_sets_verified",
            "sources": archived, "cases": details,
            "all_gene_flags_path": str((OUT / "all_gene_elite_flags.tsv").relative_to(ROOT)),
            "all_gene_flags_sha256": sha256(OUT / "all_gene_elite_flags.tsv"),
            "frozen_inputs_sha256": frozen["frozen_inputs_sha256"],
            "original_analysis_artifacts_unchanged_sha256": before,
            "network_node_coordinates_unchanged": True,
            "network_elite_nodes": sum(r["malacards_elite"] == "1" for r in nodes),
            "figure_sha256": sha256(destination),
            "source_code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                (Path(__file__), ROOT / "src/mfgh_gda/malacards_html.py")},
            "training_network_recomputation_or_sampling_performed": False,
            "raw_rankings_modified": False, "independent_literature_review_completed": False}
    write_json(elite_manifest_path, info)
    print(json.dumps({"elite_candidate_counts": {k: v["candidate_elite_count"] for k, v in details.items()},
                      "network_elite_nodes": info["network_elite_nodes"], "figure": str(destination)}, ensure_ascii=False))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    desktop = ROOT / "data/raw/malacards/user_html_complete_20261029_22f5aee9e47a"
    parser.add_argument("--lung-html", type=Path, default=desktop / "Lung Cancer - MalaCards.html")
    parser.add_argument("--lung-page2-html", type=Path, default=desktop / "Lung Cancer - MalaCards 2.html")
    parser.add_argument("--gastric-html", type=Path, default=desktop / "Gastric Cancer - MalaCards.html")
    parser.add_argument("--liver-html", type=Path, default=desktop / "Hepatocellular Carcinoma - MalaCards.html")
    parser.add_argument("--pdftoppm", type=Path, default=shutil.which("pdftoppm"))
    run(parser.parse_args())
