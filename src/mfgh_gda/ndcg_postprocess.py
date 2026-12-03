"""Binary NDCG from frozen ranks; no fitting, inference, or old-code imports."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

VERSION = 'rank256-ndcg-postprocess-v1'
SECTIONS = ('all', 'with_statement', 'no_statement')
REFERENCE_METRICS = ('AP', 'MRR', 'P@1', 'R@10')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_block(block):
    n, positives = block['candidate_count'], block['positive_ranks']
    if type(n) is not int or n < 0 or not isinstance(positives, dict):
        raise ValueError('Invalid candidate count or positive-rank mapping')
    ranks = list(positives.values())
    if any(r is not None and (type(r) is not int or not 1 <= r <= n) for r in ranks):
        raise ValueError('Ranks must be unique one-based integers, or null for unavailable positives')
    present = sorted(r for r in ranks if r is not None)
    if len(present) != len(set(present)):
        raise ValueError('Duplicate positive rank')
    return n, len(positives), present


def ndcg_from_positive_ranks(candidate_count, positive_ranks, ks=(10,)):
    """Use saved deterministic ranks, including the original stable tie order.

    Binary gains: DCG=sum(1/log2(rank+1)) for positive ranks <=K.
    IDCG uses ranks 1..min(K, number of test positives, candidate_count).
    Null ranks contribute no gain but remain in the test-positive denominator.
    Empty-positive queries have no estimate and must be excluded, not zero-filled.
    """
    if not ks or len(set(ks)) != len(ks) or any(type(k) is not int or k < 1 for k in ks):
        raise ValueError('K must contain distinct positive integers')
    n, size, ranks = validate_block(dict(candidate_count=candidate_count, positive_ranks=positive_ranks))
    if size == 0:
        raise ValueError('No test positives; exclude this query from the macro average')
    if n == 0:
        raise ValueError('Positive query has no candidate universe')
    return {
        f'NDCG@{k}': math.fsum(1 / math.log2(r + 1) for r in ranks if r <= k)
        / math.fsum(1 / math.log2(r + 1) for r in range(1, min(k, size, n) + 1))
        for k in ks
    }


def reference_metrics(block):
    n, size, ranks = validate_block(block)
    if not n or not size:
        raise ValueError('Empty evaluation query')
    return {'AP': math.fsum(j / r for j, r in enumerate(ranks, 1)) / size,
            'MRR': 1 / ranks[0] if ranks else 0.0,
            'P@1': float(bool(ranks) and ranks[0] == 1),
            'R@10': sum(r <= 10 for r in ranks) / size}


def iter_queries(path, expected_settings, fold, condition):
    previous, records = -1, {}
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            record = json.loads(line)
            disease, setting = record['disease'], record['setting']
            if (type(disease) is not int or disease < 0 or setting not in expected_settings
                    or record['fold'] != fold or record['condition'] != condition):
                raise ValueError(f'Invalid record identity: {path}:{line_number}')
            if disease != previous:
                if disease <= previous:
                    raise ValueError('Unordered or repeated disease block')
                if records:
                    if set(records) != expected_settings:
                        raise ValueError('Missing settings in a disease block')
                    yield previous, records
                previous, records = disease, {}
            if setting in records:
                raise ValueError('Duplicate disease/setting')
            records[setting] = record
    if not records or set(records) != expected_settings:
        raise ValueError('Missing final disease settings or empty rank log')
    yield previous, records


def validate_query(records):
    base = records['full']
    n, size, _ = validate_block(base)
    if not n or not size:
        raise ValueError('Empty full query')
    keys = set(base['positive_ranks'])
    groups = base['subgroups']
    a, b = (set(groups[s]['positive_ranks']) for s in SECTIONS[1:])
    if a & b or a | b != keys:
        raise ValueError('Statement groups do not partition test positives')
    for record in records.values():
        if record['candidate_count'] != n or set(record['positive_ranks']) != keys:
            raise ValueError('Candidate universe or positive identities differ between settings')
        validate_block(record)
        total = 0
        for section in SECTIONS[1:]:
            block = record['subgroups'][section]
            validate_block(block)
            if (block['candidate_count'] != groups[section]['candidate_count']
                    or set(block['positive_ranks']) != set(groups[section]['positive_ranks'])):
                raise ValueError('Subgroup identities differ between settings')
            total += block['candidate_count']
            for gene, rank in block['positive_ranks'].items():
                full_rank = record['positive_ranks'][gene]
                if (rank is None) != (full_rank is None) or rank is not None and rank > full_rank:
                    raise ValueError('Subgroup rank contradicts full rank')
        if total != n:
            raise ValueError('Subgroup candidates do not partition full candidates')


def study_metadata(directory):
    directory = Path(directory)
    manifest, summary = (read_json(directory / name) for name in ('manifest.json', 'summary.json'))
    contract = manifest['contract']
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode('utf-8')).hexdigest()
    if (manifest['contract_sha256'] != digest or summary['contract_sha256'] != digest
            or contract['model_version'] != 'sirer-rank256-30-v1'
            or contract['version'] != 'rank256-evidence-studies-v1'
            or contract['study'] not in ('semantic', 'sparsity')
            or contract['smoke'] or summary['smoke']
            or summary['status'] != 'complete' or summary['folds_completed'] != 10
            or summary['completed_fold_ids'] != list(range(1, 11))):
        raise ValueError(f'Not a complete, compatible official tenfold study: {directory}')
    reports = summary['fold_reports']
    if [r['fold'] for r in reports] != list(range(1, 11)):
        raise ValueError('Incomplete, unordered, or duplicate folds')
    return manifest, summary


def analyze_study(directory, output, ks, log=print):
    directory, output = Path(directory), Path(output)
    manifest, summary = study_metadata(directory)
    contract = manifest['contract']
    study, digest = contract['study'], manifest['contract_sha256']
    output.mkdir(exist_ok=False)
    fold_rows, sources, identities = [], {}, defaultdict(set)
    fields = ['fold', 'condition', 'setting', 'section', 'disease', 'candidate_count',
              'positive_count', *[f'NDCG@{k}' for k in ks]]
    metrics_path = output / 'disease_metrics.csv.gz'
    with gzip.open(metrics_path, 'wt', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for report in summary['fold_reports']:
            fold = report['fold']
            if report['contract_sha256'] != digest or read_json(directory / f'fold_{fold:02d}/result.json') != report:
                raise ValueError('Fold summary differs from archived fold result')
            for retention in contract['retentions']:
                cid = f'retain_{round(100 * retention):03d}'
                folder = directory / f'fold_{fold:02d}' / cid
                saved = report['conditions'][cid]
                if (saved != read_json(folder / 'result.json') or saved['status'] != 'complete'
                        or saved['contract_sha256'] != digest or saved['fold'] != fold
                        or saved['retention'] != retention or saved['study'] != study):
                    raise ValueError('Condition identity or saved result mismatch')
                path = folder / 'disease_ranks.jsonl'
                checksum = sha256(path)
                if checksum != saved['disease_ranks_sha256']:
                    raise ValueError(f'Ranking checksum mismatch: {path}')
                sources[path.relative_to(directory).as_posix()] = checksum
                log(f'study={study} fold={fold}/10 condition={cid} reading_saved_ranks', flush=True)
                sums, counts, reference_sums = {}, defaultdict(int), {}
                pairs = queries = 0
                for disease, records in iter_queries(path, set(saved['settings']), fold, cid):
                    validate_query(records)
                    queries += 1
                    pairs += records['full']['candidate_count']
                    for setting, record in records.items():
                        for section in SECTIONS:
                            block = record if section == 'all' else record['subgroups'][section]
                            if not block['positive_ranks']:
                                continue
                            key = (setting, section)
                            ndcg = ndcg_from_positive_ranks(block['candidate_count'], block['positive_ranks'], ks)
                            reference = reference_metrics(block)
                            if key not in sums:
                                sums[key] = dict.fromkeys(ndcg, 0.0)
                                reference_sums[key] = dict.fromkeys(reference, 0.0)
                            for m, value in ndcg.items():
                                sums[key][m] += value
                            for m, value in reference.items():
                                reference_sums[key][m] += value
                            counts[key] += 1
                            identities[(cid, setting, section)].add(disease)
                            writer.writerow(dict(fold=fold, condition=cid, setting=setting, section=section,
                                                 disease=disease, candidate_count=block['candidate_count'],
                                                 positive_count=len(block['positive_ranks']), **ndcg))
                if queries != saved['queries'] or pairs != saved['candidate_pairs']:
                    raise ValueError('Disease or candidate count differs from saved result')
                for setting, sections in saved['settings'].items():
                    for section in SECTIONS:
                        key = (setting, section)
                        count = counts[key]
                        if count != saved['subgroup_counts'][section] or bool(count) != bool(sections[section]):
                            raise ValueError('Subgroup count mismatch')
                        if not count:
                            continue
                        for metric, total in reference_sums[key].items():
                            if not math.isclose(total / count, sections[section][metric], abs_tol=2e-12, rel_tol=0):
                                raise ValueError(f'Rank/metric mismatch: {fold}/{cid}/{key}/{metric}')
                        means = {m: total / count for m, total in sums[key].items()}
                        anchor = {m: total / counts[('full', section)] for m, total in sums[('full', section)].items()}
                        fold_rows.append(dict(fold=fold, condition=cid, setting=setting, section=section,
                                              diseases=count, metrics=means,
                                              full_minus_setting={m: anchor[m] - value for m, value in means.items()}))
    grouped = defaultdict(list)
    for row in fold_rows:
        grouped[(row['condition'], row['setting'], row['section'])].append(row)
    rows = []
    for key, folds in sorted(grouped.items()):
        if [r['fold'] for r in folds] != list(range(1, 11)):
            raise ValueError('Cannot publish a metric with missing folds')
        for metric in fields[7:]:
            values = [r['metrics'][metric] for r in folds]
            delta = [r['full_minus_setting'][metric] for r in folds]
            rows.append(dict(condition=key[0], setting=key[1], section=key[2], metric=metric,
                             mean=statistics.mean(values), std=statistics.stdev(values),
                             fold_values=values, full_minus_setting_mean=statistics.mean(delta),
                             full_minus_setting_fold_values=delta, folds=10,
                             disease_fold_records=sum(r['diseases'] for r in folds),
                             unique_diseases=len(identities[key])))
    result = dict(version=VERSION, status='complete', study=study, source_directory=str(directory.resolve()),
                  source_contract_sha256=digest, ks=list(ks), folds_completed=10,
                  aggregation='equal disease weights within fold, then equal weights across ten folds',
                  tie_policy='original saved deterministic rank; stable descending score, ascending gene index',
                  gain='binary test relevance; logarithmic base-2 discount; ideal min(K,R,N)',
                  std_ddof=1, summary=rows, fold_reports=fold_rows,
                  raw_ranks_sha256=sources, source_summary_sha256=sha256(directory/'summary.json'),
                  source_manifest_sha256=sha256(directory/'manifest.json'),
                  analysis_source_sha256=sha256(Path(__file__)),
                  validation='recomputed AP, MRR, P@1, R@10 match each archived condition and subgroup')
    with (output/'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        scalar_fields = [k for k in rows[0] if not k.endswith('fold_values')]
        writer = csv.DictWriter(stream, fieldnames=scalar_fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    (output/'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return result


def input_inventory(root):
    """Availability report only: never infer exact DCG from aggregated scores."""
    paths = ['results/rank256_layered_ablation_all',
             'results/rank256_sensitivity/rank256_sensitivity',
             'results/rank256_ablation/rank256_ablation',
             'results/baselines/legacy']
    return [dict(directory=str(root/p), exists=(root/p).exists(),
                 rank_log_count=len(list((root/p).rglob('disease_ranks.jsonl'))) if (root/p).exists() else 0,
                 note='Not handled by this study adapter; exact ranks or per-candidate scores required. '
                      'Never derive NDCG from AP/MRR/P/R. No training or inference launched.') for p in paths]
