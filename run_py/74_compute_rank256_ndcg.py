"""Supplement frozen official tenfold rankings with disease-macro NDCG."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from mfgh_gda.ndcg_postprocess import analyze_study, input_inventory, study_metadata


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, nargs='+', help='Completed 66/67 study roots')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results/rank256_ndcg_postprocess')
    parser.add_argument('--ks', type=int, nargs='+', default=[10], help='Default: 10; optional: 10 20')
    parser.add_argument('--check-only', action='store_true', help='Inspect metadata and required paths; do not compute or write')
    args = parser.parse_args()
    if len(set(args.ks)) != len(args.ks) or any(k < 1 for k in args.ks):
        parser.error('--ks requires distinct positive integers')
    inputs = args.input_dir or [ROOT/f'results/rank256_{s}_study' for s in ('semantic', 'sparsity')]
    inputs = [p if p.is_absolute() else ROOT/p for p in inputs]
    output = args.output_dir if args.output_dir.is_absolute() else ROOT/args.output_dir
    sources = {}
    for path in inputs:
        manifest, summary = study_metadata(path)
        study = manifest['contract']['study']
        if study in sources:
            parser.error('Select at most one archived run per study; do not pool different model runs')
        sources[study] = path
        for fold in summary['fold_reports']:
            for condition in fold['conditions']:
                for name in ('result.json', 'disease_ranks.jsonl'):
                    p = path/f"fold_{fold['fold']:02d}"/condition/name
                    if not p.is_file():
                        parser.error(f'Missing archived input: {p}')
        print(f'available study={study} completed_folds=10 input={path}', flush=True)
    inventory = input_inventory(ROOT)
    if args.check_only:
        print(json.dumps(inventory, ensure_ascii=False, indent=2))
        print('check_only_complete (metadata/path inspection; rank hashes verified during computation)', flush=True)
        return
    if output.exists():
        parser.error(f'Preserve existing output; choose a new --output-dir: {output}')
    if any(output == p or output in p.parents or p in output.parents for p in inputs):
        parser.error('Output must be separate from each original study directory')
    output.mkdir(parents=True, exist_ok=False)
    (output/'input_inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        for study, path in sources.items():
            analyze_study(path, output/study, tuple(args.ks))
            print(f'saved={output/study/"summary.json"}', flush=True)
        (output/'completion.json').write_text(json.dumps(dict(status='complete', studies=list(sources), ks=args.ks,
                                                            trained=False, original_results_modified=False), indent=2), encoding='utf-8')
    except Exception as exc:
        (output/'FAILED.json').write_text(json.dumps(dict(status='failed', error=str(exc)), ensure_ascii=False, indent=2), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
