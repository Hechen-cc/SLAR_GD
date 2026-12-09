"""Resumable evaluation in separate directories; existing experiments stay frozen."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

from .ndcg_postprocess import ndcg_from_positive_ranks, read_json, sha256

VERSION = 'ndcg-supplement-v1'


def runtime_versions():
    import platform
    from importlib import metadata
    result = dict(python=platform.python_version(), platform=platform.platform())
    for package in ['numpy','scipy','scikit-learn','joblib','threadpoolctl','torch','transformers','gensim']:
        try: result[package] = metadata.version(package)
        except metadata.PackageNotFoundError: result[package] = None
    return result


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@contextmanager
def run_lock(output):
    """OS releases the lock after process termination; no stale PID removal."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stream = (output/'.ndcg.lock').open('a+b')
    stream.seek(0)
    if stream.read(1) == b'':
        stream.write(b'0'); stream.flush()
    stream.seek(0)
    locked = False
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
        yield
    finally:
        if locked:
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def bind_output(output, contract):
    output = Path(output)
    path = output/'manifest.json'
    payload = dict(version=VERSION, contract=contract, contract_sha256=digest(contract))
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f'Output contract changed; choose a new output directory: {output}')
    elif any(p.name != '.ndcg.lock' for p in output.iterdir()):
        raise ValueError(f'Refusing to mix an unrecognized existing directory: {output}')
    else:
        atomic_json(path, payload)
    return payload['contract_sha256']


def positive_rank_block(scores, candidates, relevant):
    import numpy as np
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    candidates = np.asarray(candidates, dtype=np.int64)
    if scores.shape != candidates.shape or not np.isfinite(scores).all():
        raise ValueError('Scorer returned invalid candidate scores')
    if len(np.unique(candidates)) != len(candidates) or np.any(np.diff(candidates) <= 0):
        raise ValueError('Candidates must follow unique ascending benchmark gene index order')
    order = np.argsort(-scores, kind='stable')
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order)+1)
    locations = {int(g): int(r) for g, r in zip(candidates, ranks) if int(g) in relevant}
    return dict(candidate_count=len(candidates),
                positive_ranks={str(g): locations.get(int(g)) for g in sorted(relevant)})


def evaluate_queries(output, contract_sha, fold, queries, settings, score_query, *, ks=(10,),
                     expected=None, checkpoint_every=25, require_match=True, model_metadata=None,
                     model_identity=None):
    """Checkpoint sums and byte-aligned rank logs after whole disease queries.

    score_query(disease, genes, relevant) yields (setting, scores). Scores must
    already use the original experiment's precision policy.
    """
    import numpy as np
    from .ranking import disease_ranking_metrics

    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    result_path, progress_path = output/'result.json', output/'evaluation.partial.json'
    log_path = output/'disease_ranks.jsonl'
    identity = dict(contract_sha256=contract_sha, fold=fold,
                    query_signature=digest([(int(d), len(g), sorted(map(int, r))) for d, g, r in queries]),
                    settings=list(settings), ks=list(ks), model_identity=model_identity)
    if result_path.exists():
        result = read_json(result_path)
        if (result['identity'] != identity or result['status'] != 'complete'
                or not log_path.is_file() or sha256(log_path) != result['ranks_sha256']):
            raise ValueError('Completed evaluation differs from current inputs')
        return result
    state = dict(identity=identity, completed_queries=0, candidate_pairs=0, log_bytes=0,
                 sums={s: {} for s in settings})
    if progress_path.exists():
        state = read_json(progress_path)
        if state['identity'] != identity or not 0 <= state['completed_queries'] <= len(queries):
            raise ValueError('Evaluation checkpoint differs from current inputs')
    if state['log_bytes'] and (not log_path.exists() or log_path.stat().st_size < state['log_bytes']):
        raise ValueError('Rank log is shorter than the saved checkpoint')
    if state['log_bytes']:
        h = hashlib.sha256()
        with log_path.open('rb') as previous:
            remaining = state['log_bytes']
            while remaining:
                chunk = previous.read(min(1048576, remaining)); h.update(chunk); remaining -= len(chunk)
        if h.hexdigest() != state['log_sha256']:
            raise ValueError('Saved rank-log prefix checksum differs')
    with log_path.open('r+b' if log_path.exists() else 'w+b') as stream:
        stream.truncate(state['log_bytes']); stream.seek(state['log_bytes'])
        for index in range(state['completed_queries'], len(queries)):
            disease, genes, relevant = queries[index]
            seen = set()
            for setting, scores in score_query(disease, genes, relevant):
                if setting not in settings or setting in seen:
                    raise ValueError('Unexpected or duplicate setting from scorer')
                seen.add(setting)
                if isinstance(scores, dict):
                    from .evidence_study_design import ranks_metrics
                    block = scores
                    if block['candidate_count'] != len(genes) or set(block['positive_ranks']) != set(map(str, relevant)):
                        raise ValueError('Reused ranks differ from the target candidate/positive protocol')
                    metrics = ranks_metrics(block)
                else:
                    block = positive_rank_block(scores, genes, relevant)
                    metrics = disease_ranking_metrics(scores, genes, relevant)
                metrics.update(ndcg_from_positive_ranks(len(genes), block['positive_ranks'], ks))
                for metric, value in metrics.items():
                    if not math.isfinite(value) or not 0 <= value <= 1+1e-12:
                        raise ValueError('Non-finite or out-of-range metric')
                    state['sums'][setting][metric] = state['sums'][setting].get(metric, 0.0)+value
                record = dict(**block, fold=fold, disease=int(disease), setting=setting)
                stream.write((json.dumps(record, sort_keys=True)+'\n').encode('utf-8'))
            if seen != set(settings):
                raise ValueError('Missing setting from scorer')
            state['completed_queries'] = index+1
            state['candidate_pairs'] += len(genes)
            if (index+1) % checkpoint_every == 0 or index+1 == len(queries):
                stream.flush(); os.fsync(stream.fileno()); state['log_bytes'] = stream.tell()
                state['log_sha256'] = sha256(log_path)
                atomic_json(progress_path, state)
                print(f'fold={fold} evaluated={index+1}/{len(queries)}', flush=True)
    if not queries:
        raise ValueError('No evaluation diseases')
    macro = {s: {m: total/len(queries) for m, total in values.items()} for s, values in state['sums'].items()}
    differences = {}
    for setting in settings:
        reference = (expected or {}).get(setting)
        if reference is None:
            if require_match:
                raise ValueError(f'Missing archived metric reference: {setting}')
            continue
        differences[setting] = {m: macro[setting][m]-float(value) for m, value in reference.items() if m in macro[setting]}
        if require_match and any(abs(v) > 2e-10 for v in differences[setting].values()):
            atomic_json(output/'REFERENCE_MISMATCH.json', differences)
            raise ValueError(f'Prediction differs from archived metrics for {setting}; no valid NDCG supplement published')
    result = dict(version=VERSION, identity=identity, status='complete', fold=fold,
                  evaluated_diseases=len(queries), candidate_pairs=state['candidate_pairs'],
                  macro=macro, differences_from_original=differences,
                  exact_original_run=require_match, model_metadata=model_metadata or {},
                  ranks_sha256=sha256(log_path))
    atomic_json(result_path, result)
    return result


def summarize_output(output, contract_sha, reports, requested_folds, *, run_kind):
    Path(output).mkdir(parents=True, exist_ok=True)
    reports = sorted(reports, key=lambda r:r['fold'])
    if len({r['fold'] for r in reports}) != len(reports):
        raise ValueError('Duplicate fold report')
    rows = {}
    for setting in reports[0]['macro'] if reports else []:
        rows[setting] = {}
        for metric in reports[0]['macro'][setting]:
            values = [r['macro'][setting][metric] for r in reports]
            rows[setting][metric] = dict(mean=statistics.mean(values),
                                        std=statistics.stdev(values) if len(values)>1 else 0.0,
                                        fold_values=values)
    result = dict(version=VERSION, contract_sha256=contract_sha, run_kind=run_kind,
                  status='complete' if len(reports)==requested_folds else 'partial',
                  publication_ready=[r['fold'] for r in reports]==list(range(1,11)),
                  folds_completed=len(reports), requested_folds=requested_folds,
                  std_ddof=1, summary=rows, fold_reports=reports,
                  aggregation='equal disease weights within fold, then equal fold weights')
    atomic_json(Path(output)/'summary.json', result)
    return result


def queries_from_fold(train, test, *, restrict_relevant=False):
    import numpy as np
    universe = np.unique(train[:, 0]); universe_set = set(map(int, universe))
    known, positives = defaultdict(set), defaultdict(set)
    for gene, disease in train: known[int(disease)].add(int(gene))
    for gene, disease in test: positives[int(disease)].add(int(gene))
    result = []
    for disease, relevant in sorted(positives.items()):
        if restrict_relevant: relevant = relevant & universe_set
        if relevant:
            genes = np.asarray([g for g in universe if int(g) not in known[disease]], dtype=np.int64)
            result.append((disease, genes, relevant))
    return result
