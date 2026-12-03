"""Expand Figure 9a gene labels using existing results; retain panels b/c.

No enrichment calculation, permutation sampling or model execution is invoked.
"""
from pathlib import Path
import hashlib
import json
import math
import shutil
import subprocess
import tempfile

from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import DecodedStreamObject, NameObject

from build_kegg_bubble import draw, load_rows

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/pdf/20261127_case_gene_labels"
AUDIT = ROOT / "output/analysis/20261127_case_gene_labels"
FIG = ROOT / "manuscript/figures"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = FIG / "lung_rank256_case_abc_mean_display.pdf"
    csv = ROOT / "output/analysis/20261029_rank256_case_materials/lung_kegg_top20.csv"
    summary = ROOT / "results/rank256_melgene_case_study/lung_network/summary.json"
    raw_csv = ROOT / "results/rank256_melgene_case_study/website_exports/lung_cancer_kegg_all.csv"
    protected = {str(p.relative_to(ROOT)): sha(p) for p in (source, csv, summary, raw_csv)}
    OUT.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    panel = OUT / "lung_kegg_genes_expanded.pdf"
    rows = load_rows(csv)
    display = draw(rows, panel)
    original, replacement = PdfReader(source).pages[0], PdfReader(panel).pages[0]
    width, height = float(original.mediabox.width), float(original.mediabox.height)
    scale = width / float(replacement.mediabox.width)
    panel_height = float(replacement.mediabox.height) * scale
    panel_y = height - 16 - panel_height
    if panel_y <= 0:
        raise ValueError("Invalid existing composite geometry")
    # Existing composite placed panel a below a 16-point label strip.
    # Mask exactly panel a; all pixels below it (including b/c) are preserved.
    mask = PdfWriter().add_blank_page(width=width, height=height)
    stream = DecodedStreamObject()
    stream.set_data(f"q 1 1 1 rg 0 {panel_y:.9f} {width:.9f} {panel_height:.9f} re f Q".encode())
    mask[NameObject("/Contents")] = stream
    original.merge_page(mask)
    original.merge_transformed_page(replacement, Transformation().scale(scale).translate(0, panel_y))
    output = OUT / "lung_rank256_case_abc_genes_expanded.pdf"
    writer = PdfWriter()
    writer.add_page(original)
    writer.add_metadata({"/Title": "SLAR_GD lung cancer pathway and network analysis",
                         "/Subject": "Expanded gene labels; original statistical results retained"})
    with output.open("wb") as handle:
        writer.write(handle)
    shutil.copy2(output, FIG / output.name)
    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        raise FileNotFoundError("pdftoppm is required for figure rendering and visual comparison")
    subprocess.run([pdftoppm, "-r", "216", "-singlefile", "-png", str(output), str(output.with_suffix(""))], check=True)
    # Verify b/c are pixel-identical at a fixed rendering resolution.
    with tempfile.TemporaryDirectory(prefix="lung_gene_labels_") as temp:
        rendered = []
        for name, path in (("old", source), ("new", output)):
            stem = Path(temp) / name
            subprocess.run([pdftoppm, "-r", "144", "-singlefile", "-png", str(path), str(stem)], check=True)
            with Image.open(stem.with_suffix(".png")) as picture:
                crop = picture.crop((0, math.ceil((height-panel_y)*2), picture.width, picture.height)).convert("RGB")
                rendered.append((crop.size, crop.tobytes()))
        if rendered[0] != rendered[1]:
            raise ValueError("Unexpected change below panel a")
    after = {str(p.relative_to(ROOT)): sha(p) for p in (source, csv, summary, raw_csv)}
    if after != protected:
        raise ValueError("A frozen source changed during figure update")
    report = dict(inputs_sha256=protected, source_results_unchanged=True,
        panels_b_c_pixel_identical=True, model_training=False, randomisation_recomputed=False,
        enrichment_recomputed=False, layout="Right-aligned table headers and cells; renderer-measured widths; whole symbols; ellipsis only if needed",
        displayed=display, fully_shown_rows=sum(not r["omitted_genes"] for r in display),
        total_shown_symbols=sum(len(r["shown_genes"]) for r in display),
        total_symbols=sum(len(r["genes"]) for r in display), output=str(output.relative_to(ROOT)))
    (AUDIT / "figure_update.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("inputs_sha256", "displayed")}, indent=2))


if __name__ == "__main__":
    main()
