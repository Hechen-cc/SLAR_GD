"""导入用户提供的新版案例材料，生成CGC/MalaCards标记及旧版样式的三联图。

只读取已完成网络和抽样，不训练、不重新抽样；缺失的网站参数和Elite标记不推断。
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "manuscript/figures"))

from mfgh_gda.rank256_case_study import sha256, validate_kegg_table, write_tsv
from mfgh_gda.rank256_case_materials import annotate_case_rows, read_cgc_tar, read_malacards
import build_kegg_bubble as kegg_style

CASE = ROOT / "results/rank256_melgene_case_study"
OUT = ROOT / "output/analysis/20261029_rank256_case_materials"
FIG = ROOT / "output/pdf/rank256_case_study"


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def preserve_bytes(source, destination):
    payload = source.read_bytes()
    if destination.exists() and destination.read_bytes() != payload:
        raise ValueError(f"原始材料路径已有不同内容，先核对版本：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(payload)
    return {"provided_path": str(source.resolve()), "archived_path": str(destination.relative_to(ROOT)),
            "sha256": sha256(destination), "bytes": len(payload)}


def composite(panel_paths, destination, pdftoppm):
    """Same composition, page width, panel proportions and labels as previous ABC."""
    from pypdf import PdfReader, PdfWriter, Transformation
    from reportlab.pdfgen import canvas

    readers = [PdfReader(path) for path in panel_paths]
    pages = [reader.pages[0] for reader in readers]
    width = 7.16 * 72
    scales = (width / float(pages[0].mediabox.width),
              .55 * width / float(pages[1].mediabox.width),
              .43 * width / float(pages[2].mediabox.width))
    ah, bh, ch = [float(p.mediabox.height) * scale for p, scale in zip(pages, scales)]
    block, title_space = max(bh, ch), 16
    height = title_space + ah + 20 + block + 8
    writer = PdfWriter()
    page = writer.add_blank_page(width=width, height=height)
    page.merge_transformed_page(pages[0], Transformation().scale(scales[0]).translate(0, height-title_space-ah))
    page.merge_transformed_page(pages[1], Transformation().scale(scales[1]).translate(0, 8))
    cx = .57 * width
    page.merge_transformed_page(pages[2], Transformation().scale(scales[2]).translate(cx, 8+(block-ch)/2))
    buffer = io.BytesIO()
    overlay = canvas.Canvas(buffer, pagesize=(width, height))
    overlay.setFont("Times-Bold", 12)
    overlay.drawString(4, height-title_space+3, "a")
    overlay.drawString(4, 8+block+3, "b")
    overlay.drawString(cx, 8+block+3, "c")
    overlay.save()
    page.merge_page(PdfReader(io.BytesIO(buffer.getvalue())).pages[0])
    writer.add_metadata({"/Title": "HGB-LORE-GDA current-model lung-cancer case study",
                         "/Subject": "Same frozen Top-20 for KEGG and STRING; original website values preserved"})
    with destination.open("wb") as handle:
        writer.write(handle)
    if pdftoppm:
        subprocess.run([str(pdftoppm), "-f", "1", "-singlefile", "-scale-to", "2300", "-png",
                        str(destination), str(destination.with_suffix(""))], check=True)


def import_materials(args):
    case, out, fig = CASE, OUT, FIG
    saved_path = out / "material_import_manifest.json"
    previous = json.loads(saved_path.read_text(encoding="utf-8")) if saved_path.is_file() else None
    frozen = json.loads((case / "case_input_manifest.json").read_text(encoding="utf-8"))
    for relative, expected in frozen["frozen_inputs_sha256"].items():
        if sha256(case / relative) != expected:
            raise ValueError(f"冻结输入改变：{relative}")
    lung = frozen["cases"]["lung_cancer"]["genes_in_rank_order"]
    selected = validate_kegg_table(args.kegg_csv, lung)
    if not selected:
        raise ValueError("当前表没有FDR<0.05通路；应如实记录，不用旧富集结果填图")
    with args.kegg_csv.open(encoding="utf-8-sig", newline="") as handle:
        raw_kegg = list(csv.DictReader(handle))
    malacards_paths = {"lung_cancer": ROOT / "data/raw/malacards/lung_cancer_user_export.csv",
                       "gastric_cancer": args.gastric_csv, "liver_cancer": args.liver_csv}
    mc, mc_details = {}, {}
    for key, path in malacards_paths.items():
        mc[key], mc_details[key] = read_malacards(path)
    cgc, contents = read_cgc_tar(args.cgc_tar)
    if not any("v104_GRCh38" in name for name in contents):
        raise ValueError("当前导入入口要求用户提供的CGC v104 GRCh38；其他版本需另存并显式更新合同")
    candidates = read_tsv(case / "inputs/three_cancer_top20.tsv")
    annotations = annotate_case_rows(candidates, mc, cgc)
    elite = None
    if previous and previous.get("elite_annotation_manifest"):
        elite_path = ROOT / previous["elite_annotation_manifest"]
        elite = json.loads(elite_path.read_text(encoding="utf-8"))
        flag_path = ROOT / elite["all_gene_flags_path"]
        if sha256(flag_path) != elite["all_gene_flags_sha256"] or not all(
                item["complete_elite_set"] for item in elite["cases"].values()):
            raise ValueError("已核实的Elite原始标记或完整性记录改变")
        flags = {(r["case_name"], r["gene_symbol"]): r["malacards_elite"] for r in read_tsv(flag_path)}
        for row in annotations:
            symbol = row["malacards_symbol"]
            value = flags[(row["case_name"], symbol)] if symbol else "0"
            row.update({"malacards_elite": value, "elite_status": "verified_complete_html",
                        "malacards_elite_source": previous["elite_annotation_manifest"],
                        "elite_annotation_method": "explicit_html_star" if value == "1" else
                            "absent_from_complete_elite_set" if symbol else "not_in_full_malacards_csv"})
    if len(annotations) != 60:
        raise ValueError("三个案例必须恰好60项，不能替换原始候选")
    out.mkdir(parents=True, exist_ok=True)
    sources = {
        "kegg": preserve_bytes(args.kegg_csv, case / "website_exports/lung_cancer_kegg_all.csv"),
        "gastric_malacards": preserve_bytes(args.gastric_csv, ROOT / "data/raw/malacards/gastric_cancer_user_export.csv"),
        "liver_malacards": preserve_bytes(args.liver_csv, ROOT / "data/raw/malacards/hepatocellular_carcinoma_user_export.csv"),
        "cgc_archive": preserve_bytes(args.cgc_tar, ROOT / "data/raw/cosmic/v104" / args.cgc_tar.name),
        "lung_malacards": {"archived_path": str(malacards_paths["lung_cancer"].relative_to(ROOT)),
                            "sha256": sha256(malacards_paths["lung_cancer"])},
    }
    for basename, data in contents.items():
        destination = ROOT / "data/raw/cosmic/v104" / basename
        if destination.exists() and destination.read_bytes() != data:
            raise ValueError(f"CGC归档成员与已有副本不同：{basename}")
        destination.write_bytes(data)
    write_tsv(out / "three_cancer_database_annotations.tsv", annotations)
    review_path = case / "evidence_review.tsv"
    backup = out / "evidence_review_before_material_import.tsv"
    if not backup.exists():
        shutil.copy2(review_path, backup)
    review = read_tsv(review_path)
    index = {(r["disease_id"], r["gene_symbol"]): r for r in annotations}
    for row in review:
        source = index[(row["disease_id"], row["gene_symbol"])]
        if int(row["rank"]) != int(source["rank"]):
            raise ValueError("核查表名次与原始候选不同")
        for field in ("malacards_member", "cosmic_cgc_member"):
            if row[field] and int(row[field]) != source[field]:
                raise ValueError(f"已有标注与新材料冲突，先核对：{row['gene_symbol']} {field}")
            row[field] = str(source[field])
        row["cosmic_cgc_version"] = "v104_GRCh38"
        row["cosmic_cgc_source"] = sources["cgc_archive"]["archived_path"]
        row["malacards_symbol"] = source["malacards_symbol"]
        row["malacards_match_method"] = source["malacards_match_method"]
        row["cosmic_cgc_symbol"] = source["cosmic_cgc_symbol"]
        row["cosmic_cgc_tier"] = source["cosmic_cgc_tier"]
        row["cosmic_cgc_match_method"] = source["cosmic_cgc_match_method"]
        if elite:
            for field in ("malacards_elite", "elite_status", "malacards_elite_source", "elite_annotation_method"):
                row[field] = source[field]
        if row["case_name"] != "lung_cancer":
            row["malacards_url"] = "https://www.malacards.org/card/" + (
                "gastric_cancer" if row["case_name"] == "gastric_cancer" else "hepatocellular_carcinoma")
    write_tsv(review_path, review)
    selected_path = out / "lung_kegg_top20.csv"
    with selected_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(raw_kegg[0]))
        writer.writeheader()
        writer.writerows(selected)
    summary = {}
    for key in frozen["cases"]:
        rows = [r for r in annotations if r["case_name"] == key]
        eligible = [r for r in rows if r["novelty_eligible_after_verified_symbol_audit"]]
        summary[key] = {"original_ranked_rows": len(rows),
            "malacards_raw_symbol_matches": sum(r["malacards_match_method"] == "exact_symbol" for r in rows),
            "malacards_matches_after_verified_replacement": sum(r["malacards_member"] for r in rows),
            "cgc_members": sum(r["cosmic_cgc_member"] for r in rows),
            "novelty_eligible_rows_after_verified_symbol_audit": len(eligible),
            "malacards_matches_among_novelty_eligible": sum(r["malacards_member"] for r in eligible),
            "elite_status": "not_exported_not_inferred"}
        if elite:
            summary[key].update({"elite_status": "verified_complete_html",
                                 "elite_members": sum(int(r["malacards_elite"]) for r in rows)})
    settings_path = case / "website_exports/lung_kegg_settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if args.background_confirmation:
        settings["background_confirmation"] = args.background_confirmation
        settings["background_confirmation_source"] = "explicit user reply"
    if args.shinygo_version:
        settings["tool_version"] = args.shinygo_version
    settings["raw_csv_filename"] = "lung_cancer_kegg_all.csv"
    settings["raw_csv_sha256"] = sources["kegg"]["sha256"]
    settings["status"] = "export_received_background_confirmed" if settings.get("background_confirmation") == "provided_case_background" else "export_received_actual_settings_pending"
    write_json(settings_path, settings)
    network_path = case / "lung_network/summary.json"
    network = json.loads(network_path.read_text(encoding="utf-8"))
    if network["protocol"]["predicted_unknown_genes"] != lung:
        raise ValueError("网络与富集的Top-20不同")
    panel_b = case / "lung_network/figure_panels/lung_network.pdf"
    panel_c = case / "lung_network/figure_panels/lung_permutation.pdf"
    if elite:
        panel_b = ROOT / previous["figure"]["network_panel_redrawn_for_verified_elite"]
        if sha256(panel_b) != previous["figure"]["network_panel_redrawn_sha256"]:
            raise ValueError("Elite网络面板与已核实记录不同")
    imported = {"date_utc": datetime.now(timezone.utc).isoformat(), "model_version": frozen["model_version"],
        "sources": sources, "malacards_tables": mc_details, "cgc_version": "v104_GRCh38", "cgc_genes": len(cgc),
        "cases": summary, "kegg": {"rows": len(raw_kegg), "fdr_below_005": sum(float(r["Enrichment FDR"]) < .05 for r in raw_kegg),
            "displayed": len(selected), "selection": "ascending FDR then pathway ID; at most 20 significant terms",
            "query_genes_appearing_in_any_exported_hit": sorted({g for r in raw_kegg for g in r["Genes"].split()}),
            "settings_status": settings["status"], "raw_values_modified": False},
        "network_summary_sha256": sha256(network_path), "network_results_recomputed": False,
        "network_panel_sha256": sha256(panel_b), "permutation_panel_sha256": sha256(panel_c),
        "training_performed": False, "raw_rankings_modified": False,
        "source_files_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (
            Path(__file__), ROOT / "src/mfgh_gda/rank256_case_materials.py",
            ROOT / "src/mfgh_gda/rank256_case_study.py", Path(kegg_style.__file__))},
        "pending": ["actual ShinyGO version/recognized counts if not recorded", "verified MalaCards Elite flags", "remaining direct literature review"]}
    if elite:
        imported["elite_annotation_manifest"] = previous["elite_annotation_manifest"]
        imported["pending"].remove("verified MalaCards Elite flags")
    if args.no_figures and previous and "figure" in previous:
        old_figure = ROOT / previous["figure"]["path"]
        same_sources = all(previous["sources"][key]["sha256"] == value["sha256"] for key, value in sources.items())
        previous_b_sha = previous["figure"].get("network_panel_redrawn_sha256", previous["network_panel_sha256"])
        same_panels = (previous_b_sha == imported["network_panel_sha256"]
                       and previous["permutation_panel_sha256"] == imported["permutation_panel_sha256"])
        if same_sources and same_panels and old_figure.is_file() and sha256(old_figure) == previous["figure"]["sha256"]:
            imported["figure"] = previous["figure"]
    if not args.no_figures:
        fig.mkdir(parents=True, exist_ok=True)
        panel_a = out / "lung_kegg_panel.pdf"
        kegg_style.draw(kegg_style.load_rows(selected_path), panel_a)
        destination = fig / "lung_case_abc.pdf"
        composite([panel_a, panel_b, panel_c], destination, args.pdftoppm)
        imported["figure"] = {"path": str(destination.relative_to(ROOT)), "sha256": sha256(destination),
                               "panels_b_c_reused_from_verified_new_model": True, "elite_outlines": "pending_not_inferred"}
        if elite:
            imported["figure"].update({"elite_outlines": "verified_complete_html",
                "panels_b_c_reused_from_verified_new_model": False,
                "network_results_reused_without_recomputation": True,
                "network_panel_redrawn_for_verified_elite": str(panel_b.relative_to(ROOT)),
                "network_panel_redrawn_sha256": sha256(panel_b), "permutation_panel_reused_unchanged": True})
    write_json(out / "material_import_manifest.json", imported)
    print(json.dumps({"cases": summary, "kegg": imported["kegg"], "output": str(out)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kegg-csv", type=Path, default=CASE / "website_exports/lung_cancer_kegg_all.csv")
    parser.add_argument("--gastric-csv", type=Path, default=ROOT / "data/raw/malacards/gastric_cancer_user_export.csv")
    parser.add_argument("--liver-csv", type=Path, default=ROOT / "data/raw/malacards/hepatocellular_carcinoma_user_export.csv")
    parser.add_argument("--cgc-tar", type=Path, default=ROOT / "data/raw/cosmic/v104/Cosmic_CancerGeneCensus_Tsv_v104_GRCh38.tar")
    parser.add_argument("--background-confirmation", choices=["provided_case_background", "website_default", "unknown"])
    parser.add_argument("--shinygo-version")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--pdftoppm", type=Path, default=shutil.which("pdftoppm"))
    import_materials(parser.parse_args())


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
