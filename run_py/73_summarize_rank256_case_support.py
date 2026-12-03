"""Summarize archived case support; never fit models or search literature again.

Each candidate contributes at most one count. Confirmed aliases of benchmark-
known associations retain their frozen rank but are excluded from the denominator
for new unknown candidates. This is retrospective support, not AP or accuracy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / 'results/rank256_melgene_case_study'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def summarize(evidence: Path, case_dir: Path) -> dict:
    manifest = json.loads((case_dir / 'case_input_manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['frozen_inputs_sha256'].items():
        if sha256(case_dir / name) != expected:
            raise ValueError(f'Frozen input changed: {name}')
    frozen = read_tsv(case_dir / 'inputs/three_cancer_top20.tsv')
    reviewed = read_tsv(evidence)
    key = lambda row: (row['case_name'], int(row['rank']))
    originals = {key(row): row for row in frozen}
    annotations = {key(row): row for row in reviewed}
    if len(originals) != 60 or len(annotations) != 60 or len(reviewed) != 60 or originals.keys() != annotations.keys():
        raise ValueError('Expected exactly the same 60 frozen ranked candidates.')
    for identifier, original in originals.items():
        for column, value in original.items():
            if annotations[identifier].get(column) != value:
                raise ValueError(f'Frozen candidate field changed: {identifier} {column}')
    summary = []
    for case_name in ['lung_cancer', 'gastric_cancer', 'liver_cancer']:
        rows = sorted((row for row in reviewed if row['case_name'] == case_name), key=lambda row: int(row['rank']))
        if [int(row['rank']) for row in rows] != list(range(1, 21)):
            raise ValueError(f'Incomplete ranks: {case_name}')
        if any(row['direct_disease_gene_evidence'] not in ['0', '1'] for row in rows):
            raise ValueError(f'Missing binary review decisions: {case_name}')
        excluded = [row for row in rows if row.get('alias_matches_benchmark_known') == '1']
        eligible = [row for row in rows if row.get('alias_matches_benchmark_known') != '1']
        supported = [row for row in eligible if row['direct_disease_gene_evidence'] == '1']
        if any(row['review_status'] != 'reviewed_supported' for row in supported):
            raise ValueError(f'Inconsistent support decision: {case_name}')
        if any(not row['review_status'].startswith('reviewed_') for row in eligible):
            raise ValueError(f'Unfinished eligible candidate review: {case_name}')
        n, total = len(supported), len(eligible)
        summary.append({'case_name': case_name, 'disease_name': rows[0]['disease_name'],
                        'original_top_k': len(rows), 'eligible_candidates': total,
                        'supported_candidates': n, 'support_fraction': n / total,
                        'support_percent': 100 * n / total,
                        'display': f'{n}/{total} ({100*n/total:.1f}%)',
                        'excluded_known_aliases': [row['gene_symbol'] for row in excluded],
                        'supported_symbols': [row['gene_symbol'] for row in supported]})
    return {'definition': 'directly supported eligible candidates / all eligible candidates in frozen Top-20',
            'review_scope': 'archived original-study abstracts and current metadata; retrospective annotation',
            'independent_validation_claimed': False, 'training_run': False,
            'evidence_sha256': sha256(evidence),
            'frozen_candidates_sha256': sha256(case_dir / 'inputs/three_cancer_top20.tsv'),
            'summary': summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=CASE / 'evidence_review.tsv')
    parser.add_argument('--case-dir', type=Path, default=CASE)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/analysis/20261031_case_support')
    args = parser.parse_args()
    report = summarize(args.evidence, args.case_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'case_support_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    fields = ['case_name','disease_name','original_top_k','eligible_candidates','supported_candidates','support_fraction','support_percent','display']
    with (args.output_dir / 'case_support_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(report['summary'])
    for row in report['summary']:
        print(f"{row['case_name']}: {row['display']}")
    print('No training, ranking, literature searches, or original files changed.')


if __name__ == '__main__':
    main()
