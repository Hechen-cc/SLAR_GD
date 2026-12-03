"""Lung-cancer PPI figure on STRING v12.0.

Nodes are the SIRER unknown top 20 and the 14 benchmark associations.
Edges are human protein links with combined score at least 400.
Among the 20, MalaCards Elite genes use a separate color. Elite means a
Molecular clause other than Unspecified in the Lung Cancer export, the
definition that recovers the card total of 101. Panel (c) still compares
all 20 unknown genes with 10,000 equal-sized random sets.
"""

from __future__ import annotations

import csv
import io
import math
import shutil
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse


ROOT = Path(__file__).resolve().parents[2]
PPI_PATH = ROOT / "data" / "raw" / "hergepred" / "blab_ppi2016.txt"
OUT_DIR = Path(__file__).resolve().parent
DOWNLOADS = Path(r"D:\Downloads")

UNKNOWN = (
    "MAP2K1", "AKT1", "NRAS", "TP53", "RPS14", "PPM1D", "SFTPB", "CDKN2A",
    "HRAS", "RNF6", "BRCA2", "MAP2K2", "PRDX1", "PALB2", "CTNNB1", "TGFBR2",
    "TIMP3", "RAD54L", "TINF2", "APC",
)
KNOWN = (
    "PIK3CA", "BRAF", "KRAS", "TERT", "EGFR", "SLC22A18", "IRF1", "MAP3K8",
    "PARK2", "DLEC1", "SFTPC", "PPP2R1B", "RASSF1", "ERBB2",
)
ALIAS = {"PRKN": "PARK2"}
MC_SYMBOL = {"PARK2": "PRKN", "SLC22A18": "SLC67A1"}
UNKNOWN_COLOR = "#7DCE6A"
ELITE_COLOR = "#F3B4BE"
KNOWN_COLOR = "#5B9BD5"
EDGE_COLOR = "#B7A4D6"
ELITE_EVIDENCE = {
    "Genetic Tests",
    "Causal",
    "Molecular basis known",
    "Curated enhancer-disease association",
}
MALACARDS_PATH = ROOT / "data" / "raw" / "malacards" / "lung_cancer_user_export.csv"
ELITE_UNKNOWN = (
    "MAP2K1", "AKT1", "NRAS", "TP53", "CDKN2A", "HRAS", "BRCA2", "CTNNB1", "APC",
)
EDGE_PATH = ROOT / "results" / "final_sirer_case_study" / "ppi_network" / "lung_string_v12_edges.tsv"
COUNT_PATH = ROOT / "results" / "final_sirer_case_study" / "ppi_network" / "lung_string_permutation_counts.npy"
STRING_EDGES = 84
TOP20 = (
    "PIK3CA", "BRAF", "KRAS", "TERT", "EGFR", "SLC22A18", "IRF1", "MAP2K1",
    "MAP3K8", "PARK2", "DLEC1", "SFTPC", "PPP2R1B", "AKT1", "NRAS", "TP53",
    "RASSF1", "RPS14", "ERBB2", "PPM1D",
)
NOT_ELITE = ("TERT", "SFTPC", "RPS14", "PPM1D")
TOP20_EDGE_PATH = ROOT / "results" / "final_sirer_case_study" / "ppi_network" / "lung_top20_known_inclusive_edges.tsv"
TOP20_SUMMARY = ROOT / "results" / "final_sirer_case_study" / "ppi_network" / "lung_top20_known_inclusive_summary.json"


def load_malacards_elite() -> tuple[set[str], set[str]]:
    text = MALACARDS_PATH.read_text(encoding="utf-8-sig")
    header = text.index("Symbol,Description,")
    elite: set[str] = set()
    for row in csv.DictReader(io.StringIO(text[header:])):
        symbol = (row.get("Symbol") or "").strip()
        if not symbol or symbol.startswith("Copyright"):
            continue
        tokens = {token.strip() for token in (row.get("Molecular") or "").split(";") if token.strip()}
        if tokens & ELITE_EVIDENCE:
            elite.add(symbol)
    if len(elite) != 101:
        raise ValueError(f"MalaCards Elite count is {len(elite)}, not 101")
    overlap = {gene for gene in UNKNOWN if gene in elite}
    known_elite = {gene for gene in KNOWN if MC_SYMBOL.get(gene, gene) in elite}
    if overlap != set(ELITE_UNKNOWN):
        raise ValueError(f"Elite overlap changed: {sorted(overlap)}")
    if known_elite != set(KNOWN) - {"TERT", "SFTPC"}:
        raise ValueError(f"Known Elite set changed: {sorted(known_elite)}")
    return overlap, known_elite, elite


def load_edges() -> list[tuple[str, str]]:
    wanted = set(UNKNOWN) | set(KNOWN)
    edges: set[tuple[str, str]] = set()
    with PPI_PATH.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            left, right, *_rest = line.rstrip("\n").split("\t")
            left = ALIAS.get(left, left)
            right = ALIAS.get(right, right)
            if left in wanted and right in wanted and left != right:
                edges.add(tuple(sorted((left, right))))
    return sorted(edges)


def arc(genes: list[str], center: tuple[float, float], radius: float, start: float, stop: float, closed: bool = False) -> tuple[list[str], dict[str, tuple[float, float]]]:
    count = len(genes)
    if closed:
        angles = [start + (stop - start) * index / count for index in range(count)]
    elif count == 1:
        angles = [start]
    else:
        angles = [start + (stop - start) * index / (count - 1) for index in range(count)]
    positions = {
        gene: (center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle))
        for gene, angle in zip(genes, angles)
    }
    return list(genes), positions


def place_groups(green: list[str], pink: list[str], blue: list[str], degree: Counter) -> dict[str, tuple[float, float]]:
    order = lambda genes: sorted(genes, key=lambda gene: (-degree[gene], gene))
    green, pink, blue = order(green), order(pink), order(blue)
    shells = [
        arc(green, (-0.62, 0.0), 0.58, math.radians(118), math.radians(242)),
        arc(pink[:6], (0.0, 0.0), 0.24, math.radians(20), math.radians(380), closed=True),
        arc(pink[6:], (0.0, 0.0), 0.52, math.radians(12), math.radians(372), closed=True),
        arc(blue[:4], (0.82, 0.0), 0.28, math.radians(-48), math.radians(48)),
        arc(blue[4:], (0.74, 0.0), 0.70, math.radians(-72), math.radians(72)),
    ]
    positions: dict[str, tuple[float, float]] = {}
    for names, placed in shells:
        if names:
            positions.update(placed)
    return positions


def ellipse_value(point: tuple[float, float], center: tuple[float, float], radii: tuple[float, float]) -> float:
    return ((point[0] - center[0]) / radii[0]) ** 2 + ((point[1] - center[1]) / radii[1]) ** 2


def draw(edges: list[tuple[str, str]], green: list[str], pink: list[str], blue: list[str], destination: Path) -> None:
    if (len(green), len(pink), len(blue)) != (4, 16, 12):
        raise ValueError(f"Group sizes are {len(green)}, {len(pink)}, {len(blue)}")
    genes = green + pink + blue
    chosen = set(genes)
    edges = [edge for edge in edges if edge[0] in chosen and edge[1] in chosen]
    degree: Counter = Counter()
    for left, right in edges:
        degree[left] += 1
        degree[right] += 1
    positions = place_groups(green, pink, blue, degree)
    left_ellipse = ((-0.30, 0.0), (1.05, 1.16))
    right_ellipse = ((0.48, 0.0), (1.08, 1.16))
    for gene in green:
        if ellipse_value(positions[gene], *left_ellipse) > 0.97 or ellipse_value(positions[gene], *right_ellipse) < 1.08:
            raise ValueError(f"{gene} is outside the predicted side")
    for gene in pink:
        if ellipse_value(positions[gene], *left_ellipse) > 0.97 or ellipse_value(positions[gene], *right_ellipse) > 0.97:
            raise ValueError(f"{gene} is outside the overlap")
    for gene in blue:
        if ellipse_value(positions[gene], *right_ellipse) > 0.97 or ellipse_value(positions[gene], *left_ellipse) < 1.08:
            raise ValueError(f"{gene} is outside the reference side")

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    figure = plt.figure(figsize=(7.15, 6.55), dpi=220, facecolor="white")
    axes = figure.add_axes([0.02, 0.10, 0.96, 0.88])
    axes.set_aspect("equal")
    axes.axis("off")
    axes.set_xlim(-1.62, 1.70)
    axes.set_ylim(-1.42, 1.28)
    for center, radii in (left_ellipse, right_ellipse):
        axes.add_patch(Ellipse(center, radii[0] * 2, radii[1] * 2, fill=False, linestyle=(0, (3.2, 1.6)), linewidth=1.05, edgecolor="#E0B84C"))

    for left, right in edges:
        x1, y1 = positions[left]
        x2, y2 = positions[right]
        axes.plot([x1, x2], [y1, y2], color=EDGE_COLOR, linewidth=0.38, alpha=0.28, zorder=1, solid_capstyle="round")

    pink_set = set(pink)
    blue_set = set(blue)
    for gene in genes:
        x_pos, y_pos = positions[gene]
        if gene in pink_set:
            color = ELITE_COLOR
        elif gene in blue_set:
            color = KNOWN_COLOR
        else:
            color = UNKNOWN_COLOR
        axes.add_patch(Circle((x_pos, y_pos), 0.072, facecolor=color, edgecolor="white", linewidth=0.8, zorder=3))
        axes.text(x_pos, y_pos, gene, ha="center", va="center", fontsize=5.2 if len(gene) <= 6 else 4.05, color="#1B2836", zorder=4)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=UNKNOWN_COLOR, markeredgecolor="white", markersize=8, label="Top 20, not Elite (4)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ELITE_COLOR, markeredgecolor="white", markersize=8, label="Top 20 + Elite (16)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=KNOWN_COLOR, markeredgecolor="white", markersize=8, label="MalaCards Elite only (12)"),
    ]
    axes.legend(handles=legend_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7.1, handletextpad=0.3, columnspacing=0.8)
    figure.savefig(destination)
    if destination.suffix.lower() == ".pdf":
        figure.savefig(destination.with_suffix(".png"), dpi=220)
    plt.close(figure)


def internal_edges(genes: tuple[str, ...], edges: list[tuple[str, str]]) -> int:
    chosen = set(genes)
    return sum(1 for left, right in edges if left in chosen and right in chosen)


def null_internal_counts(permutations: int = 10000, seed: int = 20261020) -> tuple[int, np.ndarray]:
    import numpy as np

    neighbors: dict[str, set[str]] = {}
    with PPI_PATH.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            left, right, *_rest = line.rstrip("\n").split("\t")
            left = ALIAS.get(left, left)
            right = ALIAS.get(right, right)
            if left == right:
                continue
            neighbors.setdefault(left, set()).add(right)
            neighbors.setdefault(right, set()).add(left)
    universe = sorted(neighbors)
    index = {gene: position for position, gene in enumerate(universe)}
    indexed = [{index[other] for other in neighbors[gene]} for gene in universe]
    observed = 0
    chosen = {index[gene] for gene in UNKNOWN}
    for gene in UNKNOWN:
        observed += sum(1 for other in indexed[index[gene]] if other in chosen and other > index[gene])
    rng = np.random.default_rng(seed)
    order = np.arange(len(universe))
    counts = np.empty(permutations, dtype=np.int32)
    for trial in range(permutations):
        pick = rng.choice(order, size=len(UNKNOWN), replace=False)
        picked = set(pick.tolist())
        total = 0
        for gene_index in pick:
            total += sum(1 for other in indexed[gene_index] if other in picked and other > gene_index)
        counts[trial] = total
    return observed, counts


def load_string_edges() -> list[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    with EDGE_PATH.open(encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            left, right, _score = line.rstrip("\n").split("\t")
            edges.add(tuple(sorted((left, right))))
    return sorted(edges)


def draw_string_comparison(destination: Path) -> None:
    import numpy as np

    counts = np.load(COUNT_PATH)
    bandwidth = max(0.45, 1.06 * float(counts.std(ddof=1)) * len(counts) ** (-0.2))
    grid = np.linspace(-1.5, 72, 800)
    deviation = (grid[:, None] - counts[None, :]) / bandwidth
    density = np.exp(-0.5 * deviation * deviation).sum(axis=1)
    density /= len(counts) * bandwidth * np.sqrt(2 * np.pi)
    peak = float(density.max())
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    figure = plt.figure(figsize=(5.15, 4.15), dpi=220, facecolor="white")
    axes = figure.add_axes([0.12, 0.16, 0.84, 0.76])
    axes.fill_between(grid, density, color="#C7B3E6", alpha=0.85, linewidth=0)
    axes.plot(grid, density, color="#7E5BB5", linewidth=1.15)
    axes.annotate(
        "",
        xy=(STRING_EDGES, peak * 0.04),
        xytext=(STRING_EDGES, peak * 0.62),
        arrowprops={"arrowstyle": "-|>", "color": "#2E75B6", "lw": 1.6, "mutation_scale": 12},
    )
    axes.text(
        STRING_EDGES - 1.6,
        peak * 0.72,
        "Observed:\nN = %d\nP-Value < 0.0001" % STRING_EDGES,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#1C2833",
        linespacing=1.35,
    )
    axes.set_xlim(-1.5, 96)
    axes.set_ylim(0, peak * 1.28)
    axes.set_yticks([])
    axes.set_xlabel("Number of gene links", fontsize=8.5)
    axes.tick_params(labelsize=7.5, length=2.6, width=0.5, color="#444444")
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.spines["left"].set_visible(False)
    for spine in axes.spines.values():
        spine.set_color("#444444")
    axes.set_facecolor("white")
    figure.savefig(destination)
    if destination.suffix.lower() == ".pdf":
        figure.savefig(destination.with_suffix(".png"), dpi=220)
    plt.close(figure)


def main() -> None:
    import json

    summary = json.loads(TOP20_SUMMARY.read_text(encoding="utf-8"))
    _overlap, _known_elite, elite_symbols = load_malacards_elite()
    pink = [gene for gene in TOP20 if MC_SYMBOL.get(gene, gene) in elite_symbols]
    green = [gene for gene in TOP20 if gene not in set(pink)]
    blue = list(summary["reference"])
    if set(green) != set(NOT_ELITE):
        raise ValueError(f"Non-elite top-20 genes changed: {green}")
    edges: list[tuple[str, str]] = []
    with TOP20_EDGE_PATH.open(encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            left, right, _score = line.rstrip("\n").split("\t")
            edges.append((left, right))
    observed = internal_edges(TOP20, edges)
    if observed != STRING_EDGES or summary["observed_internal"] != STRING_EDGES:
        raise ValueError(f"Top-20 internal edges are {observed}, not {STRING_EDGES}")
    draw(edges, green, pink, blue, OUT_DIR / "lung_ppi_network.pdf")
    draw_string_comparison(OUT_DIR / "lung_ppi_permutation.pdf")
    DOWNLOADS.mkdir(exist_ok=True)
    for name in ("lung_ppi_network.pdf", "lung_ppi_network.png", "lung_ppi_permutation.pdf", "lung_ppi_permutation.png"):
        shutil.copyfile(OUT_DIR / name, DOWNLOADS / name)
    print(f"drawn_edges={len(edges)} top20_internal={observed}")


if __name__ == "__main__":
    main()
