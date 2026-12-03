"""Plot the rank256 sensitivity experiment as a MELGene Figure-4-style 3 x 4 panel.

Reads genuine completed-fold metrics only. Exports PDF, SVG, PNG and a tidy
CSV table. No training, parameter selection, result modification or LaTeX edit.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def same_numbers(left, right):
    """Allow floating-point reduction roundoff between numerical runtimes."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_numbers(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same_numbers(a, b) for a, b in zip(left, right))
    if type(left) in (int, float) and type(right) in (int, float):
        return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-14)
    return left == right


def main():
    from mfgh_gda.rank256_experiments import (
        ANCHOR_ID, ANCHOR_PARAMS, AXES, PLOT_METRICS, VERSION, contract_digest,
        read_json, setting_for, settings_grid, summarize, validate_report,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "results/rank256_all/summary.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/rank256_parameter_sensitivity")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Explicitly label a plot containing fewer than ten completed folds")
    parser.add_argument("--error-bars", action="store_true",
                        help="Show sample SD across folds; default is mean curves like MELGene")
    args = parser.parse_args()
    payload = read_json(args.input.resolve())
    manifest_path = args.input.resolve().parent / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("Keep manifest.json beside summary.json when downloading the results")
    manifest = read_json(manifest_path)
    digest = contract_digest(manifest["contract"])
    if manifest.get("contract_sha256") != digest or payload.get("contract_sha256") != digest:
        raise SystemExit("summary and manifest do not match")
    if payload.get("version") != VERSION or manifest["contract"].get("smoke"):
        raise SystemExit("Only formal rank256 results can be plotted; smoke results are excluded")
    if payload.get("axes") != {axis: list(values) for axis, values in AXES.items()}:
        raise SystemExit("Parameter grid does not match this plotting script")
    if manifest["contract"].get("experiment") not in ("sensitivity", "all"):
        raise SystemExit("This result does not contain a sensitivity grid")
    reports = payload.get("fold_reports", [])
    fold_ids = [report["fold"] for report in reports]
    if not reports or len(set(fold_ids)) != len(reports) or any(
        type(fold) is not int or not 1 <= fold <= manifest["folds_requested"] for fold in fold_ids
    ):
        raise SystemExit("No completed folds, duplicate folds, or invalid fold ids")
    for report in reports:
        validate_report(report, digest, report["fold"])
    # Recompute from per-fold observations rather than trusting a hand-edited mean.
    summary = summarize(reports, manifest)
    if not same_numbers(payload.get("summary"), summary["summary"]) or payload.get("folds_completed") != len(reports):
        raise SystemExit("Stored summary differs from per-fold results; rerun the rank256 sensitivity experiment to regenerate it")
    n_folds = len(reports)
    if n_folds != 10 and not args.allow_partial:
        raise SystemExit("The publication figure requires ten folds; use --allow-partial for a labelled preview")
    entries = {entry["setting_id"]: entry for entry in summary["summary"]}
    if set(entries) != {s.setting_id for s in settings_grid(manifest["contract"]["experiment"])}:
        raise SystemExit("Incomplete parameter grid")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter
    import numpy as np

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#707070",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    colors = ("#578B65", "#88A968", "#4C7CA6", "#4B929A")
    markers = ("o", "s", "^", "D")
    labels = {
        "learning_rate": "Learning rate",
        "same_disease_repeats": "Same-disease unknowns per positive",
        "l2_regularization": r"$L_2$ regularization",
    }
    metric_labels = ("Macro AP", "MRR", "P@1", "R@10")
    fig, panels = plt.subplots(3, 4, figsize=(10.7, 8.0))
    fig.subplots_adjust(left=0.08, right=0.91, bottom=0.115, top=0.91, hspace=0.34, wspace=0.29)
    all_values = {}
    for metric in PLOT_METRICS:
        lower, upper = [], []
        for entry in (entries[s.setting_id] for s in settings_grid("sensitivity")):
            block = entry["metrics"][metric]
            sd = block["std"] if args.error_bars else 0.0
            lower.append(block["mean"] - sd)
            upper.append(block["mean"] + sd)
        lo, hi = min(lower), max(upper)
        padding = max((hi - lo) * 0.2, 0.0025)
        all_values[metric] = (max(0.0, lo - padding), min(1.0, hi + padding))

    csv_rows = []
    for row, (axis, values) in enumerate(AXES.items()):
        x = np.arange(len(values))
        anchor_index = list(values).index(ANCHOR_PARAMS[axis])
        for column, metric in enumerate(PLOT_METRICS):
            ax = panels[row, column]
            blocks = [entries[setting_for(axis, value)]["metrics"][metric] for value in values]
            means = [block["mean"] for block in blocks]
            stds = [block["std"] for block in blocks]
            ax.plot(x, means, color=colors[column], marker=markers[column],
                    markersize=3.7, linewidth=1.25, zorder=3)
            if args.error_bars:
                ax.errorbar(x, means, yerr=stds, fmt="none", ecolor=colors[column],
                            elinewidth=0.65, capsize=2, alpha=0.65, zorder=2)
            # An open circle identifies the frozen main-model setting.
            ax.scatter([anchor_index], [means[anchor_index]], s=58, facecolors="none",
                       edgecolors="#3D3D3D", linewidths=0.85, zorder=4)
            ax.set_xticks(x, [f"{value:g}" for value in values])
            ax.set_xlim(-0.22, len(values) - 0.78)
            ax.set_ylim(*all_values[metric])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            ax.tick_params(labelsize=8, length=2.5)
            ax.grid(True, color="#D8DDE1", linewidth=0.55, alpha=0.8)
            ax.set_axisbelow(True)
            if row == 0:
                ax.add_patch(Rectangle((0, 1.07), 1, 0.16, transform=ax.transAxes,
                                      facecolor="#E1E8F0", edgecolor="none", clip_on=False))
                ax.text(0.5, 1.15, metric_labels[column], transform=ax.transAxes,
                        ha="center", va="center", fontsize=11)
            if column == 3:
                ax.add_patch(Rectangle((1.08, 0), 0.17, 1, transform=ax.transAxes,
                                      facecolor="#E1E8F0", edgecolor="none", clip_on=False))
                ax.text(1.165, 0.5, labels[axis], rotation=-90, transform=ax.transAxes,
                        ha="center", va="center", fontsize=9.4)
            if column == 0:
                ax.text(-0.26, 1.02, f"({chr(97 + row)})", transform=ax.transAxes,
                        fontsize=13, fontweight="bold", ha="left", va="bottom")
            for value, block in zip(values, blocks):
                csv_rows.append({
                    "axis": axis, "value": value,
                    "setting_id": setting_for(axis, value),
                    "is_anchor": setting_for(axis, value) == ANCHOR_ID,
                    "metric": metric, "folds": n_folds,
                    "mean": block["mean"], "sample_std": block["std"],
                    "delta_vs_anchor_mean": block["delta_vs_anchor_mean"],
                    "uniform_unknown_per_positive": 1,
                    "same_disease_unknown_per_positive": value if axis == "same_disease_repeats" else 2,
                })
    annotation = (
        f"HGB-LORE-GDA | {n_folds} folds | Open circles: main-model setting\n"
        "Sampling axis: one uniform unknown is retained per positive; positive oversampling is unchanged."
    )
    if args.error_bars:
        annotation += "\nError bars: sample SD across folds."
    if n_folds != 10:
        annotation = f"PARTIAL PREVIEW ({n_folds}/10 folds)\n" + annotation
    fig.text(0.5, 0.035, annotation, ha="center", va="center", fontsize=8, color="#555555")

    output = args.output_dir.resolve()
    if output == args.input.resolve().parent:
        raise SystemExit("Use a figure output directory separate from the experiment result directory")
    output.mkdir(parents=True, exist_ok=True)
    stem = "rank256_parameter_sensitivity" + ("_partial" if n_folds != 10 else "")
    for extension in ("pdf", "svg", "png"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=450, bbox_inches="tight", facecolor="white")
        print(f"saved={path}")
    plt.close(fig)
    with (output / f"{stem}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


if __name__ == "__main__":
    main()
