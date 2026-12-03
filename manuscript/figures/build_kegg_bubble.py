"""Combine the ShinyGO KEGG table and bubble chart for the lung-cancer case.

Counts, gene symbols, fold enrichment, and FDR are copied from the website
export. The size key and colour bar use that table's own range.
"""

from __future__ import annotations

import csv
import argparse
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle


SOURCE = Path(__file__).resolve().parent / "lung_kegg_enrichment.csv"
OUT_DIR = Path(__file__).resolve().parent
DOWNLOADS = Path(r"D:\Downloads")

CMAP = LinearSegmentedColormap.from_list(
    "fdr_green_red",
    ["#3DCC4A", "#C6E04A", "#FFE14A", "#F5A020", "#E53935"],
)
COLOR_MIN = 10.0
COLOR_MAX = 15.0
SIZE_BREAKS = (8, 9, 10)
HEADER = "#6F86A7"
TABLE_BAND = "#DFE7F4"


def marker_area(gene_count: float) -> float:
    return (float(gene_count) / 6.0) ** 2 * 46.0


def pathway_name(raw: str) -> str:
    text = raw.strip()
    if text.startswith("Path:"):
        parts = text.split(" ", 1)
        text = parts[1] if len(parts) == 2 else text
    return text


def fit_gene_symbols(symbols, renderer, font, available_width):
    """Keep the largest number of complete symbols fitting the actual column.

    Preserve source order. Prefer retaining the final symbol when it fits just
    as many genes; never truncate a gene symbol or shrink the gene font.
    """
    full = ",".join(symbols)

    def fits(text):
        return renderer.get_text_width_height_descent(text, font, False)[0] <= available_width

    if fits(full):
        return full, list(symbols)
    for count in range(len(symbols) - 1, 0, -1):
        candidates = []
        if count >= 2:
            shown = symbols[:count - 1] + symbols[-1:]
            candidates.append((",".join(symbols[:count - 1] + ["…"] + symbols[-1:]), shown))
        candidates.append((",".join(symbols[:count] + ["…"]), symbols[:count]))
        for text, shown in candidates:
            if fits(text):
                return text, list(shown)
    raise ValueError("Gene column is too narrow to show even one complete symbol")


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    parsed = []
    for row in raw_rows:
        symbols = row["Genes"].split()
        fdr = float(row["Enrichment FDR"])
        parsed.append(
            {
                "name": pathway_name(row["Pathway"]),
                "genes": int(row["nGenes"]),
                "gene_text": ",".join(symbols),
                "gene_symbols": symbols,
                "fold": float(row["Fold Enrichment"]),
                "neglog": -math.log10(fdr),
            }
        )
    if any(item["genes"] != len(row["Genes"].split()) for item, row in zip(parsed, raw_rows)):
        raise ValueError("gene count does not match the symbol list")
    return parsed


def draw(rows: list[dict], destination: Path) -> list[dict]:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.4,
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure = plt.figure(figsize=(7.16, 2.65), dpi=220, facecolor="white")
    bubble_box = [0.560, 0.110, 0.300, 0.800]
    marker_scale = (2.45 / 4.55) ** 2
    axes = figure.add_axes(bubble_box)
    row_count = len(rows)
    y_positions = [row_count - 1 - index for index in range(row_count)]
    y_min, y_max = -0.5, row_count - 0.5
    color_min = math.floor(min(row["neglog"] for row in rows))
    color_max = math.ceil(max(row["neglog"] for row in rows))
    if color_min == color_max:
        color_max += 1
    norm = Normalize(vmin=color_min, vmax=color_max)
    counts = sorted({row["genes"] for row in rows})
    size_breaks = sorted({counts[0], counts[len(counts)//2], counts[-1]})
    axes.scatter(
        [row["fold"] for row in rows],
        y_positions,
        s=[marker_area(row["genes"]) * marker_scale for row in rows],
        c=[row["neglog"] for row in rows],
        cmap=CMAP,
        norm=norm,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )
    for boundary in range(row_count + 1):
        axes.axhline(boundary - 0.5, color="#C5CDD6", linewidth=0.45, zorder=0)
    axes.set_yticks([])
    axes.set_xlabel("Fold enrichment", fontsize=6.4, labelpad=1.5)
    x_upper = max(50, math.ceil(max(row["fold"] for row in rows) / 50) * 50)
    axes.set_xlim(0, x_upper)
    axes.set_xticks([x_upper * i / 4 for i in range(5)])
    axes.set_ylim(y_min, y_max)
    axes.tick_params(length=2.4, width=0.45, labelsize=6.2, colors="#222222")
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    for spine in axes.spines.values():
        spine.set_color("#222222")
    axes.set_facecolor("white")

    def figure_y(data_y: float) -> float:
        fraction = (data_y - y_min) / (y_max - y_min)
        return bubble_box[1] + fraction * bubble_box[3]

    header_y = figure_y(row_count - 0.5) + 0.012
    gene_left, path_left = 0.066, 0.385
    count_right, gene_right, path_right = 0.052, path_left - 0.010, bubble_box[0] - 0.008
    figure.text(count_right, header_y, "Count", color=HEADER, fontsize=6.2, fontweight="bold", ha="right", va="bottom")
    figure.text(gene_right, header_y, "Intersection genes", color=HEADER, fontsize=6.2, fontweight="bold", ha="right", va="bottom")
    figure.text(path_right, header_y, "Pathway", color=HEADER, fontsize=6.2, fontweight="bold", ha="right", va="bottom")
    for index, data_y in enumerate(y_positions):
        if index % 2 == 0:
            lower_y = figure_y(data_y - 0.5)
            upper_y = figure_y(data_y + 0.5)
            figure.add_artist(
                Rectangle(
                    (0.008, lower_y),
                    bubble_box[0] - 0.008,
                    upper_y - lower_y,
                    transform=figure.transFigure,
                    facecolor=TABLE_BAND,
                    edgecolor="none",
                    zorder=-1,
                )
            )
    for boundary in (0, row_count):
        rule_y = figure_y(boundary - 0.5)
        figure.add_artist(
            plt.Line2D(
                [0.008, bubble_box[0]],
                [rule_y, rule_y],
                transform=figure.transFigure,
                color=HEADER,
                linewidth=0.7,
                solid_capstyle="butt",
                zorder=0,
            )
        )
    gene_font = FontProperties(family="DejaVu Sans", size=5.6)
    renderer = figure.canvas.get_renderer()
    gene_width = (gene_right - gene_left) * figure.bbox.width
    displayed_rows = []
    for row, data_y in zip(rows, y_positions):
        text_y = figure_y(data_y)
        figure.text(count_right, text_y, str(row["genes"]), ha="right", va="center", fontsize=5.8, color="#222222")
        symbols = row["gene_symbols"]
        gene_text, shown = fit_gene_symbols(symbols, renderer, gene_font, gene_width)
        figure.text(gene_right, text_y, gene_text, ha="right", va="center", fontproperties=gene_font, color="#222222")
        displayed_rows.append(dict(pathway=row["name"], genes=symbols, display=gene_text,
                                   shown_genes=shown, omitted_genes=len(symbols)-len(shown)))
        label = figure.text(path_right, text_y, row["name"], ha="right", va="center", fontsize=5.7, color="#233246")
        # Preserve complete pathway names while keeping them inside the table.
        available_width = (path_right - path_left) * figure.bbox.width
        actual_width = label.get_window_extent(figure.canvas.get_renderer()).width
        if actual_width > available_width:
            label.set_fontsize(5.7 * available_width / actual_width)

    legend_axes = figure.add_axes([0.872, 0.545, 0.124, 0.36])
    legend_axes.set_xlim(0, 1)
    legend_axes.set_ylim(-0.15, len(size_breaks) + 0.35)
    legend_axes.axis("off")
    legend_axes.text(0.02, len(size_breaks) - 0.05, "Gene number", ha="left", va="bottom", fontsize=6.5)
    for index, gene_count in enumerate(size_breaks):
        y_value = len(size_breaks) - index - 0.85
        legend_axes.scatter(
            [0.16],
            [y_value],
            s=marker_area(gene_count) * marker_scale,
            c="#4A4A4A",
            edgecolors="none",
            clip_on=False,
        )
        legend_axes.text(0.40, y_value, str(gene_count), va="center", ha="left", fontsize=6.2)

    color_axes = figure.add_axes([0.921, 0.14, 0.016, 0.29])
    colorbar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=color_axes)
    ticks = list(range(color_min, color_max + 1, 2))
    if ticks[-1] != color_max:
        ticks.append(color_max)
    colorbar.set_ticks(ticks)
    colorbar.ax.tick_params(length=1.6, width=0.35, labelsize=5.8)
    colorbar.outline.set_linewidth(0.35)
    color_axes.set_title(r"$-\log_{10}$(FDR)", fontsize=6.4, pad=6)

    figure.savefig(destination)
    if destination.suffix.lower() == ".pdf":
        figure.savefig(destination.with_suffix(".png"), dpi=220)
    plt.close(figure)
    return displayed_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-stem", default="lung_unknown_kegg")
    parser.add_argument("--copy-to-downloads", action="store_true")
    args = parser.parse_args()
    rows = load_rows(args.source)
    stem = args.output_stem
    draw(rows, OUT_DIR / f"{stem}.pdf")
    if args.copy_to_downloads:
        DOWNLOADS.mkdir(exist_ok=True)
        shutil.copyfile(OUT_DIR / f"{stem}.pdf", DOWNLOADS / f"{stem}.pdf")
        shutil.copyfile(OUT_DIR / f"{stem}.png", DOWNLOADS / f"{stem}.png")


if __name__ == "__main__":
    main()
