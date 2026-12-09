"""Query the frozen final SLAR_GD rankings without fitting or scoring a model."""
from pathlib import Path
import argparse
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--disease', required=True, help='Exact benchmark disease ID, e.g. C0007120')
    parser.add_argument('--top', type=int, default=20)
    parser.add_argument('--ranking-dir', type=Path, default=ROOT/'results/rank256_final_unknown_rankings')
    args = parser.parse_args()
    if args.top < 1:
        parser.error('--top must be positive')
    import numpy as np
    meta = json.loads((args.ranking_dir/'metadata.json').read_text('utf-8'))
    if meta.get('status') != 'complete' or meta.get('format_version') != 'rank256-sirer-ranking-v1':
        parser.error('Require the completed current-model ranking archive')
    if args.disease not in meta['diseases']:
        parser.error('Disease ID is absent from the frozen benchmark')
    model = meta['model_names'].index('hgb_lore_sirer_rank256')
    disease = meta['diseases'].index(args.disease)
    scores = np.load(args.ranking_dir/'scores.npy', mmap_mode='r')
    ranks = np.load(args.ranking_dir/'ranks.npy', mmap_mode='r')
    expected = (len(meta['model_names']), len(meta['diseases']), len(meta['genes']))
    if scores.shape != expected or ranks.shape != expected:
        parser.error('Ranking arrays do not match entity metadata')
    row = ranks[model, disease]
    candidates = np.flatnonzero(row > 0)
    order = candidates[np.argsort(row[candidates], kind='stable')][:args.top]
    writer = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
    writer.writerow(('rank', 'gene', 'disease', 'score'))
    for gene in order:
        writer.writerow((int(row[gene]), meta['genes'][gene], args.disease, float(scores[model,disease,gene])))


if __name__ == '__main__':
    main()
