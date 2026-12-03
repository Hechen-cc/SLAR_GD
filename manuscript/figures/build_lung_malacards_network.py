"""MELGene-style network using the uploaded MalaCards reference.

Main display: all predicted unknown Top-20 plus the 20 highest-scoring
MalaCards protein-coding genes. Membership/overlap is defined against the
complete MalaCards export, never just the selected display references.
Supplement: all uniquely mapped MalaCards protein-coding genes plus Top-20.
No changes to model rankings, network thresholds or saved null samples.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
import networkx as nx
import numpy as np

import run_lung_string_experiment as base

ROOT = base.ROOT
OUT = ROOT / "results/final_sirer_case_study/ppi_network/malacards_network"
SOURCE = ROOT / "data/raw/malacards/lung_cancer_user_export.csv"
FIG = Path(__file__).resolve().parent
COLORS = {"prediction_only": "#A6CE82", "overlap": "#F3B4BE", "malacards_only": "#91BDE0"}
CURATED_EDGE = "#625D78"
GENE_ALIAS_SOURCES = {
    "SLC67A1": {"string_lookup_symbol": "SLC22A18",
                "url": "https://www.ncbi.nlm.nih.gov/gene/5002",
                "reason": "HGNC current symbol SLC67A1; previous symbol SLC22A18"},
}
WEB_SOURCE = "https://www.malacards.org/card/lung_cancer?Search=GH08J128166"
GUIDE_SOURCE = "https://docs.genecards.org/malacards/guide/malacard/genes"


def parse_source(path):
    text = path.read_text(encoding="utf-8-sig")
    header = text.index("Symbol,Description,")
    raw = list(csv.DictReader(io.StringIO(text[header:])))
    rows = [r for r in raw if r.get("Category") in {"Protein Coding", "RNA Gene", "Pseudogene"}]
    if len({r["Symbol"] for r in rows}) != len(rows):
        raise ValueError("Duplicate MalaCards gene symbols require review")
    for row in rows:
        tokens = {token.strip() for token in row["Molecular"].split(";")}
        row["elite_evidence_reconstructed"] = bool(tokens & {
            "Genetic Tests", "Causal", "Molecular basis known",
            "Curated enhancer-disease association",
        })
        row["score_numeric"] = float(row["Assoc. Score"])
    return rows, len(raw) - len(rows)


def save_tsv(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def legend(ax, counts, compact=False, fontsize=8.2):
    labels = (
        ("prediction_only", f"Top-20: not in MalaCards ({counts['prediction_only']})"),
        ("overlap", f"Top-20: in MalaCards ({counts['overlap']})"),
        ("malacards_only", f"MalaCards references added ({counts['malacards_only']})"),
    )
    handles = [Line2D([], [], ls="", marker="o", ms=9, mfc=COLORS[key], mec="white", label=label)
               for key, label in labels]
    handles.append(Line2D([], [], ls="", marker="o", ms=8.5, mfc="white",
                          mec=CURATED_EDGE, mew=1.4, label="Elite support (outlined)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.005),
              ncol=2 if compact else 1, frameon=False, fontsize=fontsize,
              columnspacing=1.0, handletextpad=.35, labelspacing=.65)


def draw_main(ax, records, edges, font_scale=1.0, legend_fontsize=8.2):
    groups = {key: [r for r in records if r["group"] == key] for key in COLORS}
    degree = Counter(g for edge in edges for g in edge)
    for key in groups:
        groups[key].sort(key=lambda r: (-degree[r["display_symbol"]], r["display_symbol"]))
    positions, shells = {}, []

    def arc(members, center, radius, angles):
        names = []
        for row, theta in zip(members, np.deg2rad(angles)):
            gene = row["display_symbol"]
            positions[gene] = np.array([center[0] + radius*np.cos(theta),
                                        center[1] + radius*np.sin(theta)])
            names.append(gene)
        shells.append(names)

    # MELGene-like compact set diagram: a central overlap module and two
    # peripheral crescents. High-degree nodes occupy the inner shells.
    left, middle, right = (groups[k] for k in ("prediction_only", "overlap", "malacards_only"))
    arc(left, (-.05, 0), 1.05, np.linspace(115, 245, len(left)))
    arc(middle[:5], (0, 0), .225, np.linspace(90, 450, len(middle[:5]), endpoint=False))
    arc(middle[5:], (0, 0), .50, np.linspace(85, 445, len(middle[5:]), endpoint=False))
    arc(right[:7], (.12, 0), .72, np.linspace(50, -50, len(right[:7])))
    arc(right[7:], (.05, 0), 1.06, np.linspace(80, -80, len(right[7:])))

    # Swap identities within each same-group shell to shorten edges.
    # This changes coordinates only: every node and every input edge remains.
    neighbors = {r["display_symbol"]: set() for r in records}
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    for _ in range(8):
        changed = False
        for shell in shells:
            for i, a in enumerate(shell):
                for b in shell[i+1:]:
                    pa, pb = positions[a], positions[b]
                    na, nb = neighbors[a] - {b}, neighbors[b] - {a}
                    before = sum(np.sum((pa-positions[g])**2) for g in na) + sum(np.sum((pb-positions[g])**2) for g in nb)
                    after = sum(np.sum((pb-positions[g])**2) for g in na) + sum(np.sum((pa-positions[g])**2) for g in nb)
                    if after < before - 1e-10:
                        positions[a], positions[b] = pb, pa
                        changed = True
        if not changed:
            break
    ax.add_patch(Ellipse((-.34, 0), 1.86, 2.24, fill=False, ec="#D8B960",
                        lw=1.0, ls=(0, (4, 2.5))))
    ax.add_patch(Ellipse((.35, 0), 1.86, 2.24, fill=False, ec="#D8B960",
                        lw=1.0, ls=(0, (4, 2.5))))
    for a, b in edges:
        x, y = positions[a], positions[b]
        ax.plot([x[0], y[0]], [x[1], y[1]], color="#8E7BAA", alpha=.42, lw=.43, zorder=1)
    for row in records:
        gene = row["display_symbol"]
        x, y = positions[gene]
        outlined = row["elite_evidence_reconstructed"]
        ax.add_patch(Circle((x, y), .088, fc=COLORS[row["group"]],
                           ec=CURATED_EDGE if outlined else "white",
                           lw=1.20 if outlined else .80, zorder=3))
        ax.text(x, y, gene, ha="center", va="center", fontsize=(7.7 if len(gene) <= 6 else 6.4)*font_scale,
                color="#263344", zorder=4)
    ax.set(xlim=(-1.31, 1.32), ylim=(-1.19, 1.19), aspect="equal")
    ax.axis("off")
    legend(ax, Counter(r["group"] for r in records), compact=True, fontsize=legend_fontsize)
    return {g: list(map(float, xy)) for g, xy in positions.items()}


def render_main_artifacts(records, edges):
    saved = json.loads((base.OUT / "summary.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.0, 6.7))
    positions = draw_main(ax, records, edges)
    fig.tight_layout()
    base.save_figure(fig, "lung_malacards_network")
    with np.load(base.OUT / "functional_400_null_samples.npz") as samples:
        nulls = (samples["uniform_counts"], samples["degree_matched_counts"])
    fig, axs = plt.subplots(1, 2, figsize=(13.4, 6.6), gridspec_kw={"width_ratios": [1.12, 1]})
    draw_main(axs[0], records, edges)
    base.histogram_panel(axs[1], saved["analyses"]["functional_400"], nulls)
    axs[0].text(-.01, 1.02, "b", transform=axs[0].transAxes, fontsize=17, fontweight="bold")
    axs[1].text(-.10, 1.02, "c", transform=axs[1].transAxes, fontsize=17, fontweight="bold")
    fig.tight_layout()
    base.save_figure(fig, "lung_malacards_bc")
    (OUT / "main_layout.json").write_text(json.dumps({
        "layout": "Compact overlapping ellipses, central overlap rings and peripheral crescents; within-shell edge-length minimization",
        "coordinates": positions,
        "node_table_sha256": base.sha256(OUT / "main_nodes.tsv"),
        "edge_table_sha256": base.sha256(OUT / "main_edges.tsv"),
    }, indent=2), encoding="utf-8")


def draw_full(records, edges):
    graph = nx.Graph()
    graph.add_nodes_from(r["display_symbol"] for r in records)
    graph.add_edges_from(edges)
    # A shell overview keeps isolates visible and prevents a dense component
    # from collapsing to a small ball. All genes and all edges are displayed.
    # Inner ring: the 20 predictions; outer rings: references ordered by score.
    predicted = sorted([r for r in records if r["is_prediction"]],
                       key=lambda r: r["prediction_rank"])
    other = sorted([r for r in records if not r["is_prediction"]],
                   key=lambda r: (-float(r["malacards_score"]), r["display_symbol"]))
    shells = [predicted] + [list(chunk) for chunk in np.array_split(other, 5)]
    positions = {}
    for shell_index, (members, radius) in enumerate(zip(shells, (.27, .43, .57, .71, .85, 1.0))):
        for i, row in enumerate(members):
            theta = np.pi/2 + shell_index*.07 + 2*np.pi*i/len(members)
            positions[row["display_symbol"]] = np.array([radius*np.cos(theta), radius*np.sin(theta)])
    fig, ax = plt.subplots(figsize=(16, 14))
    nx.draw_networkx_edges(graph, positions, ax=ax, edge_color="#B8B0C6", alpha=.035, width=.14)
    for key in ("malacards_only", "overlap", "prediction_only"):
        selected = [r for r in records if r["group"] == key]
        names = [r["display_symbol"] for r in selected]
        nx.draw_networkx_nodes(graph, positions, nodelist=names, ax=ax,
            node_color=COLORS[key], node_size=12 if key == "malacards_only" else 100,
            edgecolors=[CURATED_EDGE if r["elite_evidence_reconstructed"] else "white" for r in selected],
            linewidths=.40 if key == "malacards_only" else 1.0, alpha=.9)
    for row in records:
        if row["is_prediction"]:
            x, y = positions[row["display_symbol"]]
            ax.annotate(row["display_symbol"], (x, y), xytext=(4, 5), textcoords="offset points",
                        fontsize=8.5, color="#263344",
                        bbox={"facecolor": "white", "alpha": .75, "edgecolor": "none", "pad": .3})
    ax.set_title("Complete mapped protein-coding MalaCards reference + predicted Top-20",
                 fontsize=15, pad=18)
    ax.set_aspect("equal")
    ax.axis("off")
    legend(ax, Counter(r["group"] for r in records), compact=True)
    fig.tight_layout()
    base.save_figure(fig, "lung_malacards_full_reference")
    return {g: list(map(float, xy)) for g, xy in positions.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-csv", type=Path, default=SOURCE)
    parser.add_argument("--reference-count", type=int, default=20)
    parser.add_argument("--redraw-main-only", action="store_true",
                        help="Render saved main nodes/edges and existing null samples; no data or statistical recomputation")
    args = parser.parse_args()
    if args.redraw_main_only:
        with (OUT / "main_nodes.tsv").open(encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f, delimiter="\t"))
        for row in records:
            for key in ("is_prediction", "in_malacards", "elite_evidence_reconstructed"):
                row[key] = row[key] == "True"
        with (OUT / "main_edges.tsv").open(encoding="utf-8", newline="") as f:
            edges = [(r["gene1"], r["gene2"]) for r in csv.DictReader(f, delimiter="\t")]
        render_main_artifacts(records, edges)
        print(f"redrawn_nodes={len(records)} redrawn_edges={len(edges)}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists() or args.source_csv.resolve() != SOURCE.resolve():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        SOURCE.write_bytes(args.source_csv.read_bytes())
    rows, excluded = parse_source(SOURCE)
    by_symbol = {r["Symbol"]: r for r in rows}
    predicted = (base.INPUT / "lung_unknown_top20.txt").read_text(encoding="utf-8").split()
    known = (base.INPUT / "lung_known_hergepred14.txt").read_text(encoding="utf-8").split()
    coding = sorted([r for r in rows if r["Category"] == "Protein Coding"],
                    key=lambda r: (-r["score_numeric"], r["Symbol"]))
    reference = coding[:args.reference_count]
    lookup = lambda g: GENE_ALIAS_SOURCES.get(g, {}).get("string_lookup_symbol", g)
    symbols = sorted(set([lookup(r["Symbol"]) for r in rows] + predicted + known))
    proteins, mapping, mapping_records = base.map_genes(symbols)
    index = {p: i for i, p in enumerate(proteins)}
    mc_ids = {mapping[lookup(r["Symbol"])]: r for r in rows if lookup(r["Symbol"]) in mapping}
    pred_ids = {mapping[g]: g for g in predicted}
    benchmark_id_labels = {mapping[g]: g for g in known}
    if len(pred_ids) != 20:
        raise ValueError("Predicted set mapping changed")
    selected = [r for r in reference if lookup(r["Symbol"]) not in mapping]
    if selected:
        raise ValueError(f"Top reference genes cannot map; no silent replacements: {selected}")
    saved = json.loads((base.OUT / "summary.json").read_text(encoding="utf-8"))
    if saved["string_version"] != "12.5" or saved["predicted_unknown_genes"] != predicted:
        raise ValueError("Stored random controls do not match the current candidates/version")
    if base.sha256(base.FILES["protein.links"]) != saved["raw_sources"]["protein.links"]["sha256"]:
        raise ValueError("STRING source differs from stored random-control source")
    print("loading STRING functional >=400", flush=True)
    edges, _ = base.load_graph(base.FILES["protein.links"], index, 400)
    observed_ids = np.array([index[mapping[g]] for g in predicted], dtype=np.int64)
    observed = int(base.count_links(observed_ids[None, :], edges, len(proteins))[0])
    if observed != saved["analyses"]["functional_400"]["unknown_internal_edges"]:
        raise ValueError("Candidate internal link count changed")

    def node_record(protein_id, row=None):
        is_pred = protein_id in pred_ids
        row = mc_ids.get(protein_id) if row is None else row
        gene = pred_ids[protein_id] if is_pred else row["Symbol"] if row else benchmark_id_labels[protein_id]
        return {"display_symbol": gene, "string_id": protein_id,
                "is_prediction": is_pred, "prediction_rank": predicted.index(gene)+1 if is_pred else "",
                "in_malacards": row is not None,
                "malacards_symbol": row["Symbol"] if row else "",
                "malacards_score": row["score_numeric"] if row else "",
                "molecular_evidence": row["Molecular"] if row else "",
                "elite_evidence_reconstructed": row["elite_evidence_reconstructed"] if row else False,
                "group": "overlap" if is_pred and row else "prediction_only" if is_pred else
                         "malacards_only" if row else "outside_malacards"}

    main_ids = list(dict.fromkeys([mapping[g] for g in predicted] +
                                 [mapping[lookup(r["Symbol"])] for r in reference]))
    full_ids = list(dict.fromkeys([mapping[g] for g in predicted] +
                                 [mapping[lookup(r["Symbol"])] for r in coding if lookup(r["Symbol"]) in mapping]))
    main_records = [node_record(p) for p in main_ids]
    full_records = [node_record(p) for p in full_ids]
    def extract(records):
        reverse = {index[r["string_id"]]: r["display_symbol"] for r in records}
        mask = np.isin(edges // len(proteins), list(reverse)) & np.isin(edges % len(proteins), list(reverse))
        return [(reverse[int(e // len(proteins))], reverse[int(e % len(proteins))]) for e in edges[mask]]
    main_edges, full_edges = extract(main_records), extract(full_records)
    for label, records, drawn_edges in (("main", main_records, main_edges), ("full", full_records, full_edges)):
        save_tsv(OUT / f"{label}_nodes.tsv", records, list(records[0]))
        save_tsv(OUT / f"{label}_edges.tsv", [{"gene1": a, "gene2": b} for a, b in drawn_edges], ["gene1", "gene2"])
    save_tsv(OUT / "malacards_all_rows.tsv", rows, list(rows[0]))
    save_tsv(OUT / "symbol_string_mapping.tsv", mapping_records, list(mapping_records[0]))
    save_tsv(OUT / "main_reference_selection.tsv",
             [dict(reference_rank=i+1, **r) for i, r in enumerate(reference)],
             ["reference_rank"] + list(rows[0]))
    benchmarks = [dict(project_symbol=g, **node_record(mapping[g])) for g in known]
    save_tsv(OUT / "benchmark_malacards_crosscheck.tsv", benchmarks,
             ["project_symbol"] + list(main_records[0]))
    summary = {
        "analysis_date": date.today().isoformat(), "source_csv": str(SOURCE.relative_to(ROOT)),
        "source_sha256": base.sha256(SOURCE), "malacards_card_url": WEB_SOURCE, "elite_definition_url": GUIDE_SOURCE,
        "source_gene_rows": len(rows), "excluded_non_gene_rows": excluded,
        "source_category_counts": dict(Counter(r["Category"] for r in rows)),
        "elite_reconstructed_count": sum(r["elite_evidence_reconstructed"] for r in rows),
        "elite_status_provenance": "Reconstructed from exported curated Molecular evidence, consistent with official card total 101. CSV does not preserve per-row star flags; no claim of individual HTML star extraction.",
        "gene_alias_overrides": GENE_ALIAS_SOURCES,
        "selection_rule": f"All predicted Top-20 plus {args.reference_count} highest association-score protein-coding MalaCards genes; scores sorted before graph construction; overlap against full export",
        "reference_selected_count": len(reference),
        "reference_selected_symbols": [r["Symbol"] for r in reference],
        "main_node_count": len(main_records), "main_edge_count": len(main_edges),
        "main_group_counts": dict(Counter(r["group"] for r in main_records)),
        "main_isolates": [r["display_symbol"] for r in main_records if r["display_symbol"] not in {g for e in main_edges for g in e}],
        "prediction_malacards_overlap": [r["display_symbol"] for r in main_records if r["group"] == "overlap"],
        "prediction_elite_overlap": [r["display_symbol"] for r in main_records if r["is_prediction"] and r["elite_evidence_reconstructed"]],
        "full_node_count": len(full_records), "full_edge_count": len(full_edges),
        "full_layout_definition": "Inner ring: predictions in rank order. Five outer rings: all mapped protein-coding references in descending MalaCards score. All edges and isolates retained.",
        "full_group_counts": dict(Counter(r["group"] for r in full_records)),
        "unmapped_coding_genes": [r["Symbol"] for r in coding if lookup(r["Symbol"]) not in mapping],
        "benchmark_malacards_counts": {
            "present": sum(r["in_malacards"] for r in benchmarks),
            "elite_supported": sum(r["elite_evidence_reconstructed"] for r in benchmarks)},
        "network_type": "functional", "score_threshold": 400, "string_version": "12.5",
        "string_raw_sha256": saved["raw_sources"]["protein.links"]["sha256"],
        "candidate_internal_edges": observed,
        "random_control_source": str((base.OUT / "summary.json").relative_to(ROOT)),
        "random_control_source_sha256": base.sha256(base.OUT / "summary.json"),
        "random_controls": saved["analyses"]["functional_400"],
        "candidate_rankings_modified": False,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    render_main_artifacts(main_records, main_edges)
    print("drawing complete mapped reference", flush=True)
    positions = draw_full(full_records, full_edges)
    (OUT / "full_layout.json").write_text(json.dumps(positions), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["main_node_count", "main_edge_count", "main_group_counts",
        "prediction_elite_overlap", "full_node_count", "full_edge_count", "unmapped_coding_genes",
        "benchmark_malacards_counts", "candidate_internal_edges"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
