"""Only NDCG@10 for frozen trees; recover saved ranks without other metrics."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def resolve_archive(root, study, explicit=None):
    """Accept both the original server layout and an extra extracted layer."""
    if explicit is not None:
        path=Path(explicit)
        return path if path.is_absolute() else Path(root)/path
    name={'layered':'rank256_layered_ablation_all', 'ablation':'rank256_ablation',
          'sensitivity':'rank256_sensitivity'}[study]
    base=Path(root)/'results'/name
    candidates=[base,base/name]
    found=[path for path in candidates if (path/'manifest.json').is_file() and (path/'summary.json').is_file()]
    if len(found)==1:return found[0]
    if len(found)>1:
        raise ValueError('Multiple archives found; select one with --input-dir: '+', '.join(map(str,found)))
    raise FileNotFoundError('Original complete archive not found. Need manifest.json, summary.json and fold_XX models. '
                            'Use --input-dir or upload the frozen archive. Checked: '+', '.join(map(str,candidates)))


def main():
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=['layered', 'ablation', 'sensitivity'], default='layered')
    p.add_argument('--input-dir', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--folds', type=int, default=10)
    p.add_argument('--settings', nargs='+')
    p.add_argument('--ks', nargs='+', type=int, default=[10])
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--checkpoint-every', type=int, default=25)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--pca-check-only', action='store_true',
                   help='Rebuild/verify PCA only, without graph reconstruction, model prediction or tree training')
    p.add_argument('--pca-dir', type=Path, help='Save/reuse only PCA objects that match the original hashes exactly')
    p.add_argument('--recover-from', type=Path,
                   help='Predecessor 75 output: verify/copy committed ranks; never recompute AP/MRR/P/R')
    args = p.parse_args()
    if not 1 <= args.folds <= 10 or args.workers < 1 or args.checkpoint_every < 1 or args.ks != [10]:
        p.error('Require folds=1..10, positive workers/checkpoint and --ks 10')
    if args.recover_from is not None:
        if not args.recover_from.is_absolute():args.recover_from=ROOT/args.recover_from
        from mfgh_gda.ndcg_postprocess import read_json
        previous=read_json(args.recover_from/'manifest.json')['contract']
        if previous.get('task')!='frozen_tree_ndcg':
            p.error('--recover-from must point to a predecessor 75 frozen-tree output, not baseline results')
        if args.input_dir is None:args.input_dir=Path(previous['archive']['archive'])
        if args.pca_dir is None and previous.get('verified_pca_directory'):
            args.pca_dir=Path(previous['verified_pca_directory'])
    try:directory=resolve_archive(ROOT,args.study,args.input_dir)
    except (ValueError,FileNotFoundError) as error:p.error(str(error))
    print(f'archive_directory={directory}',flush=True)
    output = args.output_dir or ROOT/'results'/f'ndcg_tree_only_{args.study}'
    if not output.is_absolute(): output = ROOT/output
    if output.resolve() == directory.resolve() or directory.resolve() in output.resolve().parents or output.resolve() in directory.resolve().parents:
        p.error('Output must be separate from the original archive')
    if args.recover_from is not None:
        predecessor=args.recover_from.resolve();target=output.resolve()
        if target==predecessor or target in predecessor.parents or predecessor in target.parents:
            p.error('NDCG-only output must be separate from the predecessor; preserve its results and ranks')
    from mfgh_gda.ndcg_tree_inference import inspect_archive, init_worker
    from mfgh_gda.ndcg_tree_inference import verified_fold_pca
    from mfgh_gda.ndcg_tree_only import run_fold_only,inspect_recovery
    from mfgh_gda.ndcg_tree_only import summarize_only as summarize_output
    from mfgh_gda.ndcg_supplement import run_lock, bind_output, runtime_versions
    from mfgh_gda.ndcg_postprocess import sha256
    inspection = inspect_archive(ROOT, directory, args.settings)
    threads = inspection['original_contract']['threads']
    for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
        os.environ[key] = str(threads)
    print(f'device=cpu threads_per_worker={threads} workers={args.workers} frozen_models_verified={len(inspection["model_sha256"])}', flush=True)
    import json
    current_runtime = runtime_versions()
    archived_runtime = inspection['original_contract']['fingerprints'].get('runtime_versions', {})
    difference = {key:dict(archived=value,current=current_runtime.get(key)) for key,value in archived_runtime.items()
                  if current_runtime.get(key)!=value}
    print('archived_runtime_diff='+json.dumps(difference,ensure_ascii=False,sort_keys=True),flush=True)
    print('metric_policy=NDCG@10_ONLY original_metrics_recalculated=False tree_training=False',flush=True)
    recovery=inspect_recovery(ROOT,args.recover_from,inspection,current_runtime,args.ks) if args.recover_from else None
    pca_dir = args.pca_dir
    if args.pca_check_only and pca_dir is None:
        pca_dir = ROOT/'results/frozen_pca_cache'/args.study
    if pca_dir is not None:
        if not pca_dir.is_absolute():pca_dir=ROOT/pca_dir
        pca_dir=pca_dir.resolve()
        if pca_dir==directory.resolve() or directory.resolve() in pca_dir.parents or pca_dir in directory.resolve().parents:
            p.error('PCA cache must be separate from the original archive')
    if args.check_only:
        print('preflight_complete; data/source/model identities verified; PCA/ranks checked before use; no original metric recomputation')
        return
    if args.pca_check_only:
        if args.workers!=1:p.error('Use --workers 1 for PCA-only diagnosis')
        with run_lock(pca_dir):
            init_worker(ROOT,inspection['input_paths'],threads,pca_dir)
            for fold in range(1,args.folds+1):verified_fold_pca(fold,inspection)
        print(f'pca_checks_passed={args.folds}; no model prediction or tree training; cache={pca_dir}',flush=True)
        return
    contract = dict(task='frozen_tree_ndcg_only_v1', archive=inspection, ks=args.ks, runtime=current_runtime,
                    verified_pca_directory=str(pca_dir) if pca_dir else None,
                    metric_policy='NDCG@10_ONLY',original_metrics_recalculated=False,
                    original_prediction_identity_confirmed=False,pair_with_original_metrics=False,
                    recovery_source=recovery,
                    evaluator_sha256={str(path.relative_to(ROOT)): sha256(path) for path in
                                      [Path(__file__), ROOT/'src/mfgh_gda/ndcg_tree_inference.py',
                                       ROOT/'src/mfgh_gda/ndcg_tree_only.py',
                                       ROOT/'src/mfgh_gda/ndcg_supplement.py', ROOT/'src/mfgh_gda/ndcg_postprocess.py']})
    with run_lock(output):
        contract_sha = bind_output(output, contract)
        reports = []
        if args.workers == 1:
            init_worker(ROOT, inspection['input_paths'], threads, pca_dir)
            for fold in range(1, args.folds+1):
                reports.append(run_fold_only(fold, inspection, output, contract_sha, tuple(args.ks), args.checkpoint_every,recovery))
                summarize_output(output, contract_sha, reports, args.folds, run_kind='FROZEN_MODEL_NDCG_ONLY_REEVALUATION')
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                     initargs=(ROOT, inspection['input_paths'], threads,pca_dir)) as pool:
                fold_ids=iter(range(1,args.folds+1))
                pending={pool.submit(run_fold_only,f,inspection,output,contract_sha,tuple(args.ks),args.checkpoint_every,recovery)
                         for f in list(range(1,min(args.folds,args.workers)+1))}
                for _ in range(min(args.folds,args.workers)):next(fold_ids)
                try:
                    while pending:
                        completed,pending=wait(pending,return_when=FIRST_COMPLETED)
                        results=[future.result() for future in completed]
                        for report in results:
                            reports.append(report)
                            summarize_output(output,contract_sha,reports,args.folds,run_kind='FROZEN_MODEL_NDCG_ONLY_REEVALUATION')
                        for _ in completed:
                            next_fold=next(fold_ids,None)
                            if next_fold is not None:
                                pending.add(pool.submit(run_fold_only,next_fold,inspection,output,contract_sha,
                                                        tuple(args.ks),args.checkpoint_every,recovery))
                except BaseException:
                    for future in pending:future.cancel()
                    raise
        print(f'saved={output/"summary.json"}', flush=True)


if __name__ == '__main__':
    main()
