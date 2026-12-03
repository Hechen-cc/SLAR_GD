"""新版肺癌案例的 STRING 网络与随机对照；不训练、不读取旧案例计数。

复用上一版的计算函数和绘图样式，输入必须来自新版冻结清单。
MalaCards Elite 星号未经核实时不绘制该标注，不使用旧的推断星号。
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "manuscript/figures"))

from mfgh_gda.rank256_case_study import extract_case_inputs, sha256, write_tsv
import run_lung_string_experiment as string
import build_lung_malacards_network as style

CASE_DIR = ROOT / "results/rank256_melgene_case_study"
FIGURE_DIR = ROOT / "output/pdf/rank256_case_study"


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def verify_case_package(case_dir):
    manifest = json.loads((case_dir / "case_input_manifest.json").read_text(encoding="utf-8"))
    ranking = ROOT / "results/rank256_final_unknown_rankings"
    # Absolute Windows paths in transferred manifests are not execution targets.
    current = extract_case_inputs(ranking, ROOT / "data/processed/hergepred").manifest
    for key in ("model_version", "model", "top_k", "ranking_metadata_sha256", "cases", "association_sha256"):
        if manifest[key] != current[key]:
            raise ValueError(f"案例清单与新版正式排名不一致：{key}")
    for relative, expected in manifest["frozen_inputs_sha256"].items():
        path = (case_dir / relative).resolve()
        if not path.is_relative_to(case_dir.resolve()) or sha256(path) != expected:
            raise ValueError(f"冻结输入校验失败：{relative}")
    return manifest


def compose_bc(b_path, c_path, output):
    """Use the exact lower-row proportions of the previous three-panel figure."""
    from pypdf import PdfReader, PdfWriter, Transformation
    from reportlab.pdfgen import canvas

    readers = [PdfReader(b_path), PdfReader(c_path)]
    b, c = [reader.pages[0] for reader in readers]
    width = 7.16 * 72
    sb, sc = .55 * width / float(b.mediabox.width), .43 * width / float(c.mediabox.width)
    bh, ch = float(b.mediabox.height) * sb, float(c.mediabox.height) * sc
    block = max(bh, ch)
    writer = PdfWriter()
    page = writer.add_blank_page(width=width, height=block + 28)
    page.merge_transformed_page(b, Transformation().scale(sb).translate(0, 8))
    page.merge_transformed_page(c, Transformation().scale(sc).translate(.57 * width, 8 + (block-ch)/2))
    buffer = io.BytesIO()
    overlay = canvas.Canvas(buffer, pagesize=(width, block + 28))
    overlay.setFont("Times-Bold", 12)
    overlay.drawString(4, 11 + block, "b")
    overlay.drawString(.57 * width, 11 + block, "c")
    overlay.save()
    page.merge_page(PdfReader(io.BytesIO(buffer.getvalue())).pages[0])
    writer.add_metadata({"/Title": "Current-model lung-cancer unknown Top-20: network and permutation",
                         "/Subject": "STRING v12.5 functional links >=400; new candidate list; Elite labels pending"})
    with output.open("wb") as handle:
        writer.write(handle)


def render_preview(nodes, edges, analysis, uniform, matched, output, figure_dir, pdftoppm):
    import matplotlib.pyplot as plt

    panels = output / "figure_panels"
    panels.mkdir(exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.05, 4.12))
    positions = style.draw_main(ax, nodes, edges, font_scale=.80, legend_fontsize=6.7)
    # Old styling provides an Elite legend unconditionally. Remove only that
    # legend entry: no new Elite evidence has been supplied or inferred.
    old_legend = ax.get_legend()
    handles = getattr(old_legend, "legend_handles", None)
    if handles is None:
        handles = old_legend.legendHandles
    labels = [item.get_text() for item in old_legend.get_texts()]
    ax.legend(handles=handles[:-1], labels=labels[:-1], loc="upper center",
              bbox_to_anchor=(.5, -.005), ncol=2, frameon=False, fontsize=6.7,
              columnspacing=1.0, handletextpad=.35, labelspacing=.65)
    fig.subplots_adjust(left=.02, right=.98, top=.98, bottom=.13)
    b_path = panels / "lung_network.pdf"
    fig.savefig(b_path, bbox_inches="tight", pad_inches=.10)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.05, 3.12))
    string.histogram_panel(ax, analysis, (uniform, matched), font_scale=.78)
    fig.tight_layout(pad=.6)
    c_path = panels / "lung_permutation.pdf"
    fig.savefig(c_path, bbox_inches="tight", pad_inches=.10)
    plt.close(fig)
    destination = figure_dir / "lung_case_bc.pdf"
    compose_bc(b_path, c_path, destination)
    if pdftoppm:
        subprocess.run([str(pdftoppm), "-f", "1", "-singlefile", "-scale-to", "2300", "-png",
                        str(destination), str(destination.with_suffix(""))], check=True)
    write_json(output / "figure_layout.json", {"coordinates": positions,
        "elite_outline_status": "pending; no inferred Elite labels drawn",
        "preview_sha256": sha256(destination),
        "old_style_source_sha256": sha256(Path(style.__file__))})
    print(f"network_preview={destination}", flush=True)


def analyze(args):
    case_dir, output = args.case_dir.resolve(), args.output_dir.resolve()
    manifest = verify_case_package(case_dir)
    if not output.is_relative_to(case_dir) or output == case_dir:
        raise ValueError("网络输出必须位于当前案例目录的独立子目录")
    predicted = manifest["cases"]["lung_cancer"]["genes_in_rank_order"]
    background = (case_dir / "inputs/lung_cancer_background.txt").read_text(encoding="utf-8").split()
    if len(predicted) != 20 or not set(predicted).issubset(background):
        raise ValueError("肺癌候选集合或背景无效")
    required = (string.FILES["protein.info"], string.FILES["protein.aliases"], string.FILES["protein.links"])
    for path in (*required, args.malacards_csv):
        if not path.is_file():
            raise FileNotFoundError(path)
    protocol = {"format_version": "rank256-lung-network-v1", "model_version": manifest["model_version"],
        "case_input_manifest_sha256": sha256(case_dir / "case_input_manifest.json"),
        "predicted_unknown_genes": predicted, "background_gene_count": len(background),
        "string_version": "12.5", "species": 9606, "network_type": "functional",
        "score_threshold": 400, "reference_count": 20, "permutations": args.permutations,
        "seed": args.seed, "malacards_source_sha256": sha256(args.malacards_csv),
        "python_version": sys.version.split()[0], "numpy_version": np.__version__,
        "raw_source_sha256": {path.name: sha256(path) for path in required},
        "analysis_source_sha256": sha256(Path(__file__)),
        "string_functions_source_sha256": sha256(Path(string.__file__))}
    summary_path = output / "summary.json"
    if output.exists() and any(output.iterdir()) and not summary_path.exists():
        raise ValueError("网络目录有不完整输出，请指定新的 --output-dir")
    rows, excluded = style.parse_source(args.malacards_csv)
    coding = sorted([r for r in rows if r["Category"] == "Protein Coding"],
                    key=lambda r: (-r["score_numeric"], r["Symbol"]))
    references = coding[:20]
    lookup = lambda gene: style.GENE_ALIAS_SOURCES.get(gene, {}).get("string_lookup_symbol", gene)
    symbols = sorted(set(background + [lookup(row["Symbol"]) for row in rows]))
    proteins, mapping, mapping_rows = string.map_genes(symbols)
    protein_index = {p: i for i, p in enumerate(proteins)}
    for gene in predicted + [lookup(row["Symbol"]) for row in references]:
        if gene not in mapping:
            raise ValueError(f"候选或预选参考基因未唯一映射，不能替换名单：{gene}")
    if len({mapping[g] for g in predicted}) != len(predicted):
        raise ValueError("多个候选映射到了同一蛋白")
    mc = {}
    for row in rows:
        symbol = lookup(row["Symbol"])
        if symbol in mapping:
            pid = mapping[symbol]
            if pid in mc and mc[pid]["Symbol"] != row["Symbol"]:
                raise ValueError("MalaCards 多基因映射同一蛋白，需要先核对别名")
            mc[pid] = row
    pred_ids = {mapping[g]: g for g in predicted}
    selected_ids = list(dict.fromkeys([mapping[g] for g in predicted] +
                                      [mapping[lookup(row["Symbol"])] for row in references]))
    nodes = []
    for pid in selected_ids:
        is_prediction, row = pid in pred_ids, mc.get(pid)
        gene = pred_ids[pid] if is_prediction else row["Symbol"]
        nodes.append({"display_symbol": gene, "string_id": pid, "is_prediction": is_prediction,
            "prediction_rank": predicted.index(gene)+1 if is_prediction else "",
            "in_malacards": row is not None, "malacards_symbol": row["Symbol"] if row else "",
            "malacards_score": row["score_numeric"] if row else "",
            "elite_status": "not_verified", "elite_evidence_reconstructed": False,
            "group": "overlap" if is_prediction and row else "prediction_only" if is_prediction else "malacards_only"})
    print("loading STRING v12.5 functional score>=400", flush=True)
    edges, degree = string.load_graph(string.FILES["protein.links"], protein_index, 400)
    names = [node["display_symbol"] for node in nodes]
    display_mapping = {node["display_symbol"]: node["string_id"] for node in nodes}
    displayed = string.extract_case_edges(edges, len(proteins), names, display_mapping, protein_index)
    pool = np.array(sorted({protein_index[mapping[g]] for g in background if g in mapping}), dtype=np.int64)
    observed_ids = np.array([protein_index[mapping[g]] for g in predicted], dtype=np.int64)
    observed = int(string.count_links(observed_ids[None, :], edges, len(proteins))[0])
    if observed != sum(a in predicted and b in predicted for a, b in displayed):
        raise ValueError("展示网络与全网络的候选内部连边数不同")
    output.mkdir(parents=True, exist_ok=True)
    sample_path = output / "functional_400_null_samples.npz"
    if summary_path.exists():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if saved["protocol"] != protocol or sha256(sample_path) != saved["null_sample_sha256"]:
            raise ValueError("网络协议、来源或已保存抽样改变，请指定新的 --output-dir")
        with np.load(sample_path) as samples:
            if (not np.array_equal(samples["background"], pool)
                    or not np.array_equal(samples["observed"], observed_ids)
                    or not np.array_equal(samples["protein_ids"], proteins)):
                raise ValueError("已保存抽样的蛋白编号或背景不同")
            uniform_sets, matched_sets = samples["uniform_samples"], samples["degree_matched_samples"]
            uniform = string.count_links(uniform_sets, edges, len(proteins))
            matched = string.count_links(matched_sets, edges, len(proteins))
            if (not np.array_equal(uniform, samples["uniform_counts"])
                    or not np.array_equal(matched, samples["degree_matched_counts"])):
                raise ValueError("复算已保存抽样的连边数不符")
        strata = saved["degree_strata"]
        print("verified saved new-model null samples; no resampling", flush=True)
    else:
        uniform_sets, matched_sets, strata = string.sample_controls(
            pool, observed_ids, degree, args.permutations, args.seed)
        uniform = string.count_links(uniform_sets, edges, len(proteins))
        matched = string.count_links(matched_sets, edges, len(proteins))
        np.savez_compressed(sample_path, uniform_samples=uniform_sets, degree_matched_samples=matched_sets,
            uniform_counts=uniform, degree_matched_counts=matched, protein_ids=np.array(proteins),
            observed=observed_ids, background=pool)
    analysis = {"unknown_internal_edges": observed, "uniform": string.null_summary(uniform, observed),
                "degree_matched": string.null_summary(matched, observed)}
    write_tsv(output / "nodes.tsv", nodes)
    write_tsv(output / "edges.tsv", [{"gene1": a, "gene2": b} for a, b in displayed], ["gene1", "gene2"])
    write_tsv(output / "gene_string_mapping.tsv", mapping_rows)
    write_tsv(output / "reference_selection.tsv", [
        {"reference_rank": i+1, "gene_symbol": row["Symbol"], "association_score": row["score_numeric"]}
        for i, row in enumerate(references)])
    summary = {"protocol": protocol, "analysis_utc": datetime.now(timezone.utc).isoformat(),
        "training_performed": False, "case_nodes": len(nodes), "case_edges": len(displayed),
        "group_counts": dict(Counter(node["group"] for node in nodes)),
        "malacards_gene_rows": len(rows), "malacards_non_gene_rows_excluded": excluded,
        "reference_selection": "20 highest association-score protein-coding MalaCards genes, selected before constructing network",
        "reference_symbols": [r["Symbol"] for r in references],
        "candidate_malacards_members": [node["display_symbol"] for node in nodes if node["group"] == "overlap"],
        "elite_annotation": "pending verification; no historical inferred Elite flags reused",
        "mapping_alias_overrides": style.GENE_ALIAS_SOURCES,
        "background_definition": "all model-sortable unknown lung genes uniquely mapped to STRING; unique proteins; observed genes included",
        "background_unique_proteins": len(pool),
        "background_unmapped_or_ambiguous": [g for g in background if g not in mapping],
        "full_network_nodes": len(proteins), "full_network_edges": len(edges),
        "candidate_full_network_degrees": {g: int(degree[protein_index[mapping[g]]]) for g in predicted},
        "isolates_in_display": [g for g in names if not any(g in e for e in displayed)],
        "degree_matching": "0 isolated; then 1, 2-3, 4-7, ...; full human-network degree; exact stratum counts per draw",
        "degree_strata": strata, "analysis": analysis, "null_sample_sha256": sha256(sample_path)}
    write_json(summary_path, summary)
    print(json.dumps({"case_nodes": len(nodes), "case_edges": len(displayed),
                      "candidate_internal_edges": observed, "groups": summary["group_counts"],
                      "uniform": analysis["uniform"], "degree_matched": analysis["degree_matched"]}), flush=True)
    if not args.no_figures:
        render_preview(nodes, displayed, analysis, uniform, matched, output,
                       args.figure_dir.resolve(), args.pdftoppm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=CASE_DIR / "lung_network")
    parser.add_argument("--malacards-csv", type=Path, default=style.SOURCE)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--pdftoppm", type=Path, default=shutil.which("pdftoppm"))
    args = parser.parse_args()
    if args.permutations < 2:
        parser.error("permutations must be at least 2")
    analyze(args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
