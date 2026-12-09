"""Re-evaluate frozen HGB classifiers, with PCA and original-metric checks."""
from __future__ import annotations

import json
from pathlib import Path

from .ndcg_postprocess import read_json, sha256
from .ndcg_supplement import evaluate_queries, queries_from_fold

_CONTEXT = {}


def inspect_archive(root, directory, settings=None):
    import hashlib
    root, directory = Path(root), Path(directory)
    manifest, summary = read_json(directory/'manifest.json'), read_json(directory/'summary.json')
    contract = manifest['contract']
    expected_digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    if (manifest['contract_sha256'] != expected_digest or summary['contract_sha256'] != expected_digest
            or contract['smoke'] or contract['model_version'] != 'sirer-rank256-30-v1'
            or summary['status'] != 'complete' or summary['folds_completed'] != 10):
        raise ValueError('Require the complete frozen rank256 official tenfold archive')
    all_settings = [v['setting_id'] for v in contract['grid']]
    selected = list(settings) if settings else all_settings
    if len(set(selected)) != len(selected) or not set(selected) <= set(all_settings):
        raise ValueError('Unknown or duplicate setting selection')
    source_hashes = {}
    for relative, expected in contract['fingerprints']['source_files_sha256'].items():
        path = root/relative
        actual = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if actual != expected:
            raise ValueError(f'Frozen inference dependency changed: {relative}')
        source_hashes[relative] = actual
    inputs = {}
    for key, expected in contract['fingerprints']['input_files_sha256'].items():
        if key == 'lore_lookup': path = root/'data/processed/lore/pair_embedding_lookup.npz'
        elif key == 'statement_cache': path = root/'data/processed/lore/sirer_statement_cache.npz'
        elif key == 'official_folds': path = root/'data/raw/hergepred/dis_gene_cv10.json'
        elif key.startswith('biological_views/'): path = root/'data/processed/hergepred'/key
        else: path = root/'data/processed'/key
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Input absent or checksum mismatch: {path}')
        inputs[key] = str(path)
    models = {}
    for fold in range(1, 11):
        folder = directory/f'fold_{fold:02d}'
        state, report = read_json(folder/'training_state.json'), read_json(folder/'result.json')
        if state['contract_sha256'] != expected_digest or report['contract_sha256'] != expected_digest:
            raise ValueError('Fold contract mismatch')
        for name in selected:
            entry = state['models'][name]; path = folder/(name+'.joblib')
            if not path.is_file() or sha256(path) != entry['model_sha256']:
                raise ValueError(f'Trained model checksum differs: {path}')
            models[f'{fold}/{name}'] = entry['model_sha256']
    return dict(archive=str(directory.resolve()), source_manifest_sha256=sha256(directory/'manifest.json'),
                source_summary_sha256=sha256(directory/'summary.json'), settings=selected,
                model_sha256=models, frozen_sources=source_hashes, input_paths=inputs,
                original_contract=contract)


def init_worker(root, inputs, threads, pca_dir=None):
    from threadpoolctl import threadpool_limits
    from .data import load_processed
    from .features import load_biological_views
    from .splits import load_hergepred_folds
    from .lore_features import LoreProjector
    from .sirer_evidence_audit import load_statement_cache
    root = Path(root)
    _CONTEXT['limits'] = threadpool_limits(limits=threads)
    data = load_processed(root/'data/processed/hergepred')
    _CONTEXT.update(root=root, data=data,
                    pca_dir=Path(pca_dir) if pca_dir else None,
                    views=load_biological_views(root/'data/processed/hergepred/biological_views'),
                    folds=load_hergepred_folds(root/'data/raw/hergepred/dis_gene_cv10.json', data),
                    lookup=LoreProjector.load(Path(inputs['lore_lookup']), n_diseases=data.n_diseases),
                    statements=load_statement_cache(Path(inputs['statement_cache'])))


def verified_fold_pca(fold, inspection, diagnostics_dir=None):
    """Restore a hash-identical PCA or reconstruct and verify before use.

    A mismatched projector is never used for prediction or saved as a cache.
    Existing PCA files must have both their original array hashes and file hash.
    """
    import joblib
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split
    from .rank256_experiments import array_sha256
    from .ndcg_supplement import atomic_json, runtime_versions
    from threadpoolctl import threadpool_info
    folder = Path(inspection['archive'])/f'fold_{fold:02d}'
    report = read_json(folder/'result.json')
    contract = inspection['original_contract']
    expected = dict(components_sha256=report['pca_components_sha256'], mean_sha256=report['pca_mean_sha256'])
    identity = dict(fold=fold, source_contract_sha256=report['contract_sha256'], **expected)
    cache = _CONTEXT.get('pca_dir')
    cache_folder = Path(cache)/f'fold_{fold:02d}' if cache else None
    projector = _CONTEXT['lookup']
    if cache_folder and (cache_folder/'pca.joblib').is_file():
        metadata_path = cache_folder/'verified_pca.json'
        if not metadata_path.is_file():
            raise ValueError('PCA cache has no verification metadata; preserve it and use another --pca-dir')
        metadata = read_json(metadata_path)
        path = cache_folder/'pca.joblib'
        if metadata['identity'] != identity or metadata['pca_file_sha256'] != sha256(path):
            raise ValueError('Verified PCA cache identity/file checksum differs')
        pca = joblib.load(path)
        print(f'fold={fold} loading_verified_PCA_cache', flush=True)
    else:
        seed = contract['seed']+fold-1
        train, _, _ = _CONTEXT['folds'][fold-1]
        fit, _ = train_test_split(train, test_size=0.1, random_state=seed)
        print(f'fold={fold} rebuilding_PCA_for_frozen_model', flush=True)
        projector.fit(fit[:, 0], fit[:, 1], seed=seed)
        pca = projector.pca
    if (not isinstance(pca, PCA) or pca.whiten
            or pca.components_.shape[0] != contract['pca_dim']
            or pca.components_.shape[1] != len(pca.mean_)):
        raise ValueError('PCA type/whitening/dimensions differ from archived projection')
    actual = dict(components_sha256=array_sha256(pca.components_), mean_sha256=array_sha256(pca.mean_))
    if actual != expected:
        target = Path(diagnostics_dir)/f'fold_{fold:02d}' if diagnostics_dir else cache_folder
        diagnostic = dict(fold=fold, expected=expected, actual=actual,
                          components_match=actual['components_sha256']==expected['components_sha256'],
                          mean_match=actual['mean_sha256']==expected['mean_sha256'],
                          archived_runtime=contract['fingerprints'].get('runtime_versions', {}),
                          current_runtime=runtime_versions(), current_threadpools=threadpool_info(),
                          action='STOP; no tree training, graph rebuild or evaluation performed')
        if target:
            target.mkdir(parents=True, exist_ok=True)
            atomic_json(target/'PCA_MISMATCH.json', diagnostic)
        raise ValueError(f'fold {fold}: PCA reconstruction differs (mean_match={diagnostic["mean_match"]}, '
                         f'components_match={diagnostic["components_match"]}). '
                         f'Use the archived numerical environment; no tree retraining. Diagnostics: {target}')
    projector.pca = pca
    projector.n_components = int(pca.components_.shape[0])
    provenance = dict(identity=identity, source='verified_cache' if cache_folder and (cache_folder/'pca.joblib').is_file()
                      else 'verified_reconstruction')
    if cache_folder and not (cache_folder/'pca.joblib').exists():
        cache_folder.mkdir(parents=True, exist_ok=True)
        path = cache_folder/'pca.joblib'
        temporary = path.with_suffix('.joblib.tmp')
        joblib.dump(pca, temporary, compress=3)
        temporary.replace(path)
        atomic_json(cache_folder/'verified_pca.json', dict(identity=identity, pca_file_sha256=sha256(path),
                                                         runtime=runtime_versions()))
        print(f'fold={fold} PCA_verified cache_saved={path}', flush=True)
    if cache_folder:
        provenance.update(path=str(cache_folder/'pca.joblib'), pca_file_sha256=sha256(cache_folder/'pca.joblib'))
    return provenance


def reusable_ranks(root, fold, name, expected_model_sha, expected_metrics):
    mapping = {'anchor': ('semantic', 'full'),
               'minus_semantic_composition': ('semantic', 'counts_only'),
               'structure_only': ('sparsity', 'structure'),
               'structure_literature': ('sparsity', 'structure_lore')}
    if name not in mapping:
        return None, None
    study, source_setting = mapping[name]
    folder = root/f'results/rank256_{study}_study/fold_{fold:02d}/retain_100'
    if not (folder/'result.json').exists() or not (folder/'disease_ranks.jsonl').exists():
        return None, None
    saved = read_json(folder/'result.json')
    if saved['training']['models'][source_setting]['sha256'] != expected_model_sha:
        return None, None
    if any(abs(value-saved['settings'][source_setting]['all'][m]) > 2e-12 for m, value in expected_metrics.items()):
        return None, None
    path = folder/'disease_ranks.jsonl'
    if sha256(path) != saved['disease_ranks_sha256']:
        raise ValueError('Potentially reusable ranking log is corrupted')
    records = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['setting'] == source_setting:
                disease = row['disease']
                if disease in records or row['fold'] != fold or row['condition'] != 'retain_100':
                    raise ValueError('Duplicate or incompatible reused ranking')
                records[disease] = dict(candidate_count=row['candidate_count'], positive_ranks=row['positive_ranks'])
    if len(records) != saved['queries']:
        raise ValueError('Incomplete reusable ranking log')
    return records, dict(path=str(path), sha256=saved['disease_ranks_sha256'], model_sha256=expected_model_sha)


def run_fold(fold, inspection, output, contract_sha, ks, checkpoint_every):
    import gc
    import joblib
    import numpy as np
    from .rank256_sirer import sirer_input
    from .splits import pairs_to_matrix
    from .v5_features import build_final21_scorer

    directory = Path(inspection['archive']); folder = directory/f'fold_{fold:02d}'
    report = read_json(folder/'result.json'); contract = inspection['original_contract']
    state = read_json(folder/'training_state.json')
    expected = {s: report['settings'][s]['macro'] for s in inspection['settings']}
    train, test, _ = _CONTEXT['folds'][fold-1]
    queries = queries_from_fold(train, test)
    if len(queries) != report['evaluated_diseases'] or sum(len(g) for _, g, _ in queries) != report['candidate_pairs']:
        raise ValueError('Reconstructed query population differs from archived run')
    if (Path(output)/f'fold_{fold:02d}/result.json').exists():
        return evaluate_queries(Path(output)/f'fold_{fold:02d}', contract_sha, fold, queries,
                                inspection['settings'], lambda *a: (), ks=ks, expected=expected)
    cache, reuse_provenance, models = {}, {}, {}
    for name in inspection['settings']:
        rows, provenance = reusable_ranks(_CONTEXT['root'], fold, name,
                                         inspection['model_sha256'][f'{fold}/{name}'], expected[name])
        if rows is not None:
            cache[name] = rows; reuse_provenance[name] = provenance
            print(f'fold={fold} setting={name} reuse_verified_ranks', flush=True)
        else:
            path = folder/(name+'.joblib')
            if sha256(path) != inspection['model_sha256'][f'{fold}/{name}']:
                raise ValueError('Model file changed after preflight')
            models[name] = joblib.load(path)
    scorer, pca_provenance = None, None
    if models:
        seed = contract['seed']+fold-1
        pca_provenance = verified_fold_pca(fold, inspection, output)
        print(f'fold={fold} PCA_verified rebuilding_outer_train_graph', flush=True)
        scorer = build_final21_scorer(pairs_to_matrix(train, _CONTEXT['data'].association.shape),
                                     _CONTEXT['views'], matrix_rank=contract['matrix_rank'],
                                     hypergraph_rank=contract['hypergraph_rank'], seed=seed)
    definitions = {v['setting_id']: v for v in contract['grid']}

    def score(disease, genes, relevant):
        features = None
        if models:
            pairs = np.column_stack((genes, np.full(len(genes), disease, dtype=np.int64)))
            counts = _CONTEXT['statements'].lookup(genes, pairs[:, 1])
            _, features = sirer_input(scorer.pair_features(pairs), _CONTEXT['lookup'].transform(genes, pairs[:, 1]), counts)
        for name in inspection['settings']:
            if name in cache:
                if disease not in cache[name]: raise ValueError('Missing disease in reused rankings')
                yield name, cache[name][disease]
            else:
                removed = set(definitions[name]['removed_columns'])
                columns = [i for i in range(30) if i not in removed]
                x = np.ascontiguousarray(features[:, columns], dtype=np.float32)
                yield name, models[name].predict_proba(x)[:, 1].astype(np.float32)
        if scorer is not None: scorer.clear_path_cache()
    result = evaluate_queries(Path(output)/f'fold_{fold:02d}', contract_sha, fold, queries,
                              inspection['settings'], score, ks=ks, expected=expected,
                              checkpoint_every=checkpoint_every,
                              model_metadata={'reused_ranks': reuse_provenance, 'pca': pca_provenance})
    del scorer, models, cache
    gc.collect()
    return result
