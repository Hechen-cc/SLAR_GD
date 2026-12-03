"""Fixed-model seed stability: full, no statements, no PCA (coverage kept).

No tuning, seed selection or modification of historical artifacts. Every new
seed rebuilds fit/calibration splits, structural SVDs, PCA, sampling and HGB.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
import time

from .rank256_paired_statistics import write_json, write_csv

ROOT = Path(__file__).resolve().parents[2]
VERSION = "rank256-multiseed-fixed-model-v1"
SEEDS = (20260826, 20260926, 20261026)
METRICS = ("AP", "NDCG@10", "MRR", "P@1", "R@10", "HR@10")
REFERENCE_SEED = 20260826
_CONTEXT = {}


def definitions():
    from .rank256_experiments import Setting, ANCHOR_PARAMS
    return (Setting("full", "fixed_seed_stability", None, dict(ANCHOR_PARAMS)),
            Setting("without_statements", "fixed_seed_stability", None, dict(ANCHOR_PARAMS), tuple(range(23, 30))),
            Setting("without_pca_keep_coverage", "fixed_seed_stability", None, dict(ANCHOR_PARAMS), tuple(range(6, 22))))


def seed_schedule(seed, fold):
    if type(seed) is not int or not 0 <= seed < 2**32-10000 or not 1 <= fold <= 10:
        raise ValueError("Invalid seed/fold")
    value = seed+fold-1
    return dict(split=value, structural_svd=value, pca=value, sampler=value+1000,
                model=value+3001, balance=value+3001+97)


def array_fingerprint(array):
    """Keep the established hash convention, including zero-row exclusions."""
    import hashlib
    import numpy as np
    from .rank256_experiments import array_sha256
    value = np.ascontiguousarray(array)
    if value.size:
        return array_sha256(value)
    return hashlib.sha256(f"{value.dtype}:{value.shape}".encode()).hexdigest()


def source_dependencies():
    from .ablation_checkpoint import CORE_SOURCE_NAMES
    package = ROOT/"src/mfgh_gda"
    pending = ["rank256_multiseed", "lore_coverage_control", "rank256_experiments", "rank256_paired_statistics"]
    pending += [name.removesuffix(".py") for name in CORE_SOURCE_NAMES]
    found = set()
    while pending:
        name = pending.pop()
        path = package/(name+".py")
        if path in found or not path.is_file():
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                pending.append(node.module.split(".")[0])
    # Lazy imports below are included by AST walking, independent of execution.
    return tuple(sorted(found))


def safe_output(root, output, protected=()):
    root, output = Path(root).resolve(), Path(output).resolve()
    base = root/"results"
    if output == base or not output.is_relative_to(base):
        raise ValueError("Choose a dedicated results/ subdirectory")
    for p in protected:
        p = Path(p).resolve()
        if output == p or output.is_relative_to(p) or p.is_relative_to(output):
            raise ValueError("Output overlaps a frozen source directory")
    return output


def inspect_reference(source, coverage, fingerprints, threads):
    """Validate saved ranks; reusing results never requires loading old trees."""
    from .ndcg_postprocess import read_json, sha256
    from .sirer_parameter_sensitivity import contract_digest
    from .lore_coverage_control import reference_records, block_metrics
    source, coverage = Path(source), Path(coverage)
    manifest, summary = read_json(source/"manifest.json"), read_json(source/"summary.json")
    control_manifest, control_summary = read_json(coverage/"manifest.json"), read_json(coverage/"summary.json")
    c = manifest["contract"]
    old = c["fingerprints"]
    from .rank256_sirer import FEATURE_NAMES, MODEL_VERSION
    if (c.get("version") != "rank256-evidence-studies-v1" or c.get("study") != "sparsity"
            or c.get("model_version") != MODEL_VERSION or c.get("feature_names") != list(FEATURE_NAMES)
            or c.get("seed") != REFERENCE_SEED or c.get("threads") != threads or c.get("smoke")
            or c.get("matrix_rank") != 256 or manifest["contract_sha256"] != contract_digest(c)
            or not summary.get("official_tenfold_complete")):
        raise ValueError("Reference is not the complete current-model default-seed run")
    for key in ("input_files_sha256", "runtime_versions"):
        if old[key] != fingerprints[key]:
            raise ValueError(f"Reference {key} differs. Use its original environment, or --fresh-all-seeds to train all seeds together in this environment.")
    for name, expected in old["source_files_sha256"].items():
        from .ablation_checkpoint import file_sha256
        if file_sha256(ROOT/name, source=True) != expected:
            raise ValueError(f"Frozen reference source differs: {name}; use --fresh-all-seeds")
    if (control_manifest["contract_sha256"] != contract_digest(control_manifest["contract"])
            or control_manifest["contract"].get("source_contract_sha256") != manifest["contract_sha256"]
            or control_manifest["contract"].get("smoke") or control_manifest["contract"].get("threads") != threads
            or not control_summary.get("official_tenfold_complete")):
        raise ValueError("Coverage-preserving control must match the same default-seed full model")
    archive = {}
    for parent in (source, coverage):
        for name in ("manifest.json", "summary.json"):
            archive[str((parent/name).resolve())] = sha256(parent/name)
    for fold in range(1, 11):
        folder = source/f"fold_{fold:02d}/retain_100"
        target = coverage/f"fold_{fold:02d}"
        original, ctrl = read_json(folder/"result.json"), read_json(target/"result.json")
        if (original.get("status") != "complete" or original.get("fold") != fold
                or original.get("contract_sha256") != manifest["contract_sha256"]
                or original.get("disease_ranks_sha256") != sha256(folder/"disease_ranks.jsonl")
                or ctrl.get("status") != "complete" or ctrl.get("fold") != fold
                or ctrl.get("contract_sha256") != control_manifest["contract_sha256"]
                or ctrl.get("smoke") or ctrl.get("ranks_sha256") != sha256(target/"disease_ranks.jsonl")):
            raise ValueError(f"Corrupt/incomplete default-seed rank archive: fold {fold}")
        records = reference_records(folder, fold)
        seen, sums = set(), {s.setting_id: {m:0.0 for m in METRICS} for s in definitions()}
        with (target/"disease_ranks.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                d = row["disease"]
                full = {k:records[d]["full"][k] for k in ("candidate_count", "positive_ranks")}
                other = row["settings"]["without_pca_keep_coverage"]
                if (d in seen or row["fold"] != fold or not row["structural_replay_exact"]
                        or row["settings"]["full_frozen"] != full
                        or other["candidate_count"] != full["candidate_count"]
                        or set(other["positive_ranks"]) != set(full["positive_ranks"])):
                    raise ValueError("Unpaired default-seed/control rank records")
                seen.add(d)
                for name, block in (("full",full), ("without_statements",records[d]["structure_lore"]),
                                    ("without_pca_keep_coverage",other)):
                    values = block_metrics(block)
                    for m in METRICS:
                        sums[name][m] += values[m]
        if seen != set(records):
            raise ValueError("Missing reference diseases")
        for name, values in sums.items():
            expected = (ctrl["macro"][name] if name == "without_pca_keep_coverage"
                        else original["settings"]["full" if name == "full" else "structure_lore"]["all"])
            for m in METRICS:
                if m in expected and abs(values[m]/len(seen)-expected[m]) > 2e-12:
                    raise ValueError("Reference ranks disagree with original metrics")
        for path in (folder/"result.json",folder/"disease_ranks.jsonl",target/"result.json",target/"disease_ranks.jsonl"):
            archive[str(path.resolve())] = sha256(path)
    return archive


def restore_component_layout(pca, description):
    """Restore the actual fitted memory strides, never search for matching scores."""
    import numpy as np
    from .rank256_experiments import array_sha256
    a = np.asarray(pca.components_)
    shape, strides = tuple(description["shape"]), tuple(description["strides"])
    if (a.shape != shape or len(shape) != 2 or any(s <= 0 for s in strides)
            or array_sha256(a) != description["sha256"]):
        raise ValueError("Saved PCA parameter/layout identity differs")
    size = a.itemsize+sum((n-1)*s for n,s in zip(shape, strides))
    if size > 100_000_000:
        raise ValueError("Unexpected PCA component storage size")
    restored = np.ndarray(shape, dtype=a.dtype, buffer=np.empty(size, dtype=np.uint8), strides=strides)
    restored[:] = a
    if not np.array_equal(restored, a):
        raise ValueError("PCA layout restoration changed values")
    pca.components_ = restored
    return pca


def dump_joblib(path, value):
    import joblib
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


def init_worker(lookup, cache, threads):
    from threadpoolctl import threadpool_limits
    from .data import load_processed
    from .features import load_biological_views
    from .lore_features import LoreProjector
    from .sirer_evidence_audit import load_statement_cache
    from .splits import load_hergepred_folds
    with threadpool_limits(limits=threads):
        data = load_processed(ROOT/"data/processed/hergepred")
        statements = load_statement_cache(Path(cache))
        if statements.n_diseases != data.n_diseases or len(statements.gene_degree) != data.n_genes:
            raise ValueError("Statement-cache identifiers differ from benchmark")
        _CONTEXT.update(data=data, views=load_biological_views(ROOT/"data/processed/hergepred/biological_views"),
                        folds=load_hergepred_folds(ROOT/"data/raw/hergepred/dis_gene_cv10.json", data),
                        lookup=LoreProjector.load(Path(lookup), n_diseases=data.n_diseases), statements=statements)
    print(f"worker_pid={os.getpid()} loaded threads={threads}", flush=True)


def validate_completed(folder, result, contract_sha, seed, fold):
    from .ndcg_postprocess import sha256
    from .lore_coverage_control import block_metrics
    if (result.get("version") != VERSION or result.get("status") != "complete"
            or result.get("contract_sha256") != contract_sha or result.get("seed") != seed
            or result.get("fold") != fold or result.get("evaluated_diseases",0) < 1
            or set(result.get("macro",{})) != {s.setting_id for s in definitions()}):
        raise ValueError("Incompatible completed seed/fold result")
    for name, h in result["artifact_sha256"].items():
        if sha256(folder/name) != h:
            raise ValueError(f"Completed artifact changed: {folder/name}")
    path = folder/"disease_ranks.jsonl"
    if "disease_ranks.jsonl" not in result["artifact_sha256"]:
        raise ValueError("Completed fold lacks a committed positive-rank log")
    sums = {s.setting_id:{m:0.0 for m in METRICS} for s in definitions()}
    previous, count = -1, 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (row.get("seed") != seed or row.get("fold") != fold or type(row.get("disease")) is not int
                    or row["disease"] <= previous or set(row.get("settings",{})) != set(sums)):
                raise ValueError("Completed rank-log query identity differs")
            previous = row["disease"]
            full = row["settings"]["full"]
            for name,block in row["settings"].items():
                if block["candidate_count"] != full["candidate_count"] or set(block["positive_ranks"]) != set(full["positive_ranks"]):
                    raise ValueError("Completed branch uses different candidates or positives")
                for m,v in block_metrics(block).items():
                    if m in METRICS:
                        sums[name][m] += v
            count += 1
    if (count != result["evaluated_diseases"] or any(set(result["macro"][s]) != set(METRICS) for s in sums)
            or any(abs(sums[s][m]/count-result["macro"][s][m])>2e-12 for s in sums for m in METRICS)):
        raise ValueError("Completed macro metrics disagree with saved positive ranks")


def summarize(directory, contract_sha, seeds, folds, smoke):
    import statistics
    from .ndcg_postprocess import read_json
    directory = Path(directory)
    reports = []
    for seed in seeds:
        for fold in range(1,folds+1):
            folder = directory/f"seed_{seed}/fold_{fold:02d}"
            if (folder/"result.json").exists():
                r = read_json(folder/"result.json")
                validate_completed(folder,r,contract_sha,seed,fold)
                reports.append(r)
    per_seed, overall, contrasts = [], [], []
    for seed in seeds:
        rs = [r for r in reports if r["seed"] == seed]
        if not rs:
            continue
        for s in definitions():
            for metric in METRICS:
                values = [r["macro"][s.setting_id][metric] for r in rs]
                per_seed.append(dict(seed=seed,setting=s.setting_id,metric=metric,folds=len(rs),
                                     mean=statistics.mean(values),fold_std=statistics.stdev(values) if len(values)>1 else 0.0))
    complete = len(reports) == len(seeds)*folds
    if complete:
        for s in definitions():
            for metric in METRICS:
                means = [r["mean"] for r in per_seed if r["setting"] == s.setting_id and r["metric"] == metric]
                overall.append(dict(setting=s.setting_id,metric=metric,mean_across_seed_means=statistics.mean(means),
                                    seed_std=statistics.stdev(means) if len(means)>1 else 0.0,seed_means=means))
        for s in definitions()[1:]:
            for metric in METRICS:
                seed_deltas = [statistics.mean(r["macro"]["full"][metric]-r["macro"][s.setting_id][metric]
                                               for r in reports if r["seed"] == seed) for seed in seeds]
                fold_deltas = [statistics.mean(r["macro"]["full"][metric]-r["macro"][s.setting_id][metric]
                                               for r in reports if r["fold"] == fold) for fold in range(1,folds+1)]
                contrasts.append(dict(control=s.setting_id,metric=metric,full_minus_control=statistics.mean(seed_deltas),
                                      per_seed_delta=seed_deltas,seed_averaged_fold_differences=fold_deltas,
                                      positive_seed_means=sum(v>0 for v in seed_deltas)))
    result = dict(version=VERSION,contract_sha256=contract_sha,status="complete" if complete else "partial",smoke=smoke,
                  requested_seeds=list(seeds),requested_folds_per_seed=folds,seed_folds_completed=len(reports),
                  seed_folds_requested=len(seeds)*folds,official_three_seed_tenfold_complete=complete and not smoke and len(seeds)>=3 and folds==10,
                  per_seed=per_seed,seed_stability=overall,contrasts=contrasts,fold_reports=reports,
                  estimator="Mean diseases within fold, equal folds within seed, then equal seeds; no seed selection",
                  original_main_table_replaced=False,seed_fold_pairs_are_not_independent_replicates=True)
    write_json(directory/"summary.json",result)
    if per_seed:
        write_csv(directory/"per_seed_metrics.csv",per_seed)
    return result


def import_reference(seed, fold, output, contract, contract_sha):
    from .ndcg_postprocess import read_json, sha256
    from .lore_coverage_control import reference_records, block_metrics
    source = Path(contract["reference_source"])/f"fold_{fold:02d}/retain_100"
    coverage = Path(contract["reference_coverage"])/f"fold_{fold:02d}"
    folder = Path(output)/f"seed_{seed}/fold_{fold:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    records = reference_records(source, fold)
    path = folder/"disease_ranks.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    sums = {s.setting_id:{m:0.0 for m in METRICS} for s in definitions()}
    with (coverage/"disease_ranks.jsonl").open(encoding="utf-8") as stream, temporary.open("w",encoding="utf-8") as target:
        for line in stream:
            row = json.loads(line)
            d = row["disease"]
            blocks = {"full":{k:records[d]["full"][k] for k in ("candidate_count","positive_ranks")},
                      "without_statements":{k:records[d]["structure_lore"][k] for k in ("candidate_count","positive_ranks")},
                      "without_pca_keep_coverage":row["settings"]["without_pca_keep_coverage"]}
            for name, block in blocks.items():
                for m,v in block_metrics(block).items():
                    if m in METRICS:
                        sums[name][m] += v
            target.write(json.dumps(dict(seed=seed,fold=fold,disease=d,settings=blocks),sort_keys=True)+"\n")
    temporary.replace(path)
    n = len(records)
    result = dict(version=VERSION,status="complete",contract_sha256=contract_sha,seed=seed,fold=fold,
                  mode="imported_original_frozen_ranks",training_performed=False,evaluated_diseases=n,
                  macro={s:{m:v/n for m,v in values.items()} for s,values in sums.items()},
                  artifact_sha256={"disease_ranks.jsonl":sha256(path)},
                  source_results={str(p):sha256(p) for p in (source/"result.json", coverage/"result.json")})
    write_json(folder/"result.json",result)
    return result


def checked_split(train, test, invalid, shape, seed, smoke=False):
    import numpy as np
    from sklearn.model_selection import train_test_split
    linear = lambda a: a[:,0]*shape[1]+a[:,1]
    if np.intersect1d(linear(train),np.r_[linear(test),linear(invalid)]).size:
        raise ValueError("Outer training edges overlap test/invalid edges")
    graph, calibration = train_test_split(train,test_size=.1,random_state=seed)
    if np.intersect1d(linear(graph),linear(calibration)).size:
        raise ValueError("Fit graph overlaps calibration positives")
    return graph, calibration[:256] if smoke else calibration


def run_fold(seed,fold,output,contract,contract_sha,checkpoint_every):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=contract["threads"]):
        return _run_fold(seed,fold,Path(output),contract,contract_sha,checkpoint_every)


def _run_fold(seed,fold,output,contract,contract_sha,checkpoint_every):
    import hashlib
    import joblib
    import numpy as np
    from .ndcg_postprocess import read_json,sha256
    from .rank256_experiments import array_sha256,calibration_features,fit_setting
    from .rank256_sirer import sirer_input
    from .experiments import calibration_dataset
    from .lore_coverage_control import rank_block,block_metrics,queries_from_pairs
    from .splits import pairs_to_matrix
    from .v5_features import build_final21_scorer
    started = time.perf_counter()
    folder = output/f"seed_{seed}/fold_{fold:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(f"seed={seed} fold={fold} {s}",flush=True)
    schedule = seed_schedule(seed,fold)
    data,views,lookup,statements = (_CONTEXT[k] for k in ("data","views","lookup","statements"))
    train,test,invalid = _CONTEXT["folds"][fold-1]
    graph,calibration = checked_split(train,test,invalid,data.association.shape,schedule["split"],contract["smoke"])
    split_hashes = {k:array_fingerprint(v) for k,v in (("outer_train",train),("test",test),("invalid",invalid),("fit_graph",graph),("calibration",calibration))}
    state_path = folder/"training_state.json"
    state = read_json(state_path) if state_path.exists() else dict(contract_sha256=contract_sha,seed=seed,fold=fold,
                                                                seed_schedule=schedule,split_hashes=split_hashes,models={})
    if (state.get("contract_sha256") != contract_sha or state.get("split_hashes") != split_hashes
            or state.get("seed_schedule") != schedule or state.get("seed") != seed or state.get("fold") != fold):
        raise ValueError("Saved seed/fold/split identity differs")
    if not isinstance(state.get("models"),dict) or set(state["models"])-{s.setting_id for s in definitions()}:
        raise ValueError("Unexpected saved classifier branch")
    if "pca" in state:
        if sha256(folder/"pca.joblib") != state["pca"]["file_sha256"]:
            raise ValueError("Saved PCA changed")
        lookup.pca = restore_component_layout(joblib.load(folder/"pca.joblib"),state["pca"]["components"])
        lookup.n_components = int(lookup.pca.n_components_)
        if array_sha256(lookup.pca.mean_) != state["pca"]["mean_sha256"]:
            raise ValueError("Saved PCA mean changed")
        log("restored_saved_PCA no_refit")
    else:
        log("fitting_PCA_on_fit_graph_pairs")
        lookup.fit(graph[:,0],graph[:,1],seed=schedule["pca"])
        dump_joblib(folder/"pca.joblib",lookup.pca)
        state["pca"] = dict(file_sha256=sha256(folder/"pca.joblib"),mean_sha256=array_sha256(lookup.pca.mean_),
                            components=dict(shape=list(lookup.pca.components_.shape),strides=list(lookup.pca.components_.strides),
                                            sha256=array_sha256(lookup.pca.components_)))
        write_json(state_path,state)
    if "inputs_sha256" not in state:
        log("building_shared_calibration all_three_branches_same_rows")
        scorer = build_final21_scorer(pairs_to_matrix(graph,data.association.shape),views,
                                      matrix_rank=contract["matrix_rank"],hypergraph_rank=contract["hypergraph_rank"],seed=schedule["structural_svd"])
        batch = calibration_dataset(scorer,data.association,calibration,same_disease_repeats=2,seed=schedule["sampler"])
        x = calibration_features(batch,lookup,statements)
        arrays = dict(features=x,labels=batch.labels,pair_ids=batch.pair_ids,sample_types=np.asarray(batch.sample_types,dtype=str),repeat_ids=batch.repeat_ids,
                      genes=batch.gene_ids,diseases=batch.disease_ids,counts=statements.lookup(batch.gene_ids,batch.disease_ids),
                      fit_graph_pairs=graph,calibration_pairs=calibration)
        temporary = folder/"calibration_inputs.npz.tmp"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream,**arrays)
        temporary.replace(folder/"calibration_inputs.npz")
        state["inputs_sha256"] = sha256(folder/"calibration_inputs.npz")
        state["array_sha256"] = {k:array_sha256(v) for k,v in arrays.items()}
        write_json(state_path,state)
        del batch,scorer,arrays,x
        gc.collect()
    if sha256(folder/"calibration_inputs.npz") != state["inputs_sha256"]:
        raise ValueError("Saved calibration snapshot changed")
    with np.load(folder/"calibration_inputs.npz",allow_pickle=False) as payload:
        arrays = {k:payload[k] for k in payload.files}
    if set(arrays) != set(state["array_sha256"]) or any(array_sha256(v) != state["array_sha256"][k] for k,v in arrays.items()):
        raise ValueError("Calibration arrays differ from committed history")
    batch = SimpleNamespace(**{k:arrays[k] for k in ("labels","pair_ids","sample_types","repeat_ids")})
    models = {}
    for setting in definitions():
        name = setting.setting_id
        path = folder/(name+".joblib")
        if name in state["models"]:
            entry = state["models"][name]
            if (entry["history"]["setting"] != setting.record() or sha256(path) != entry["sha256"]
                    or entry["history"]["model_seed"] != schedule["model"]
                    or entry["history"]["input_width"] != setting.input_width):
                raise ValueError("Trained branch or classifier changed")
            models[name] = joblib.load(path)
        else:
            log(f"training={name} width={setting.input_width}")
            begin = time.perf_counter()
            model,history = fit_setting(arrays["features"],batch,setting,schedule["split"],contract["smoke"])
            dump_joblib(path,model)
            state["models"][name] = dict(history=history,sha256=sha256(path),fit_seconds=time.perf_counter()-begin)
            models[name] = model
            write_json(state_path,state)
            log(f"trained={name} seconds={time.perf_counter()-begin:.1f}")
    for key in ("labels_sha256","balanced_row_indices_sha256","calibration_pair_ids_sha256"):
        if len({r["history"][key] for r in state["models"].values()}) != 1:
            raise ValueError("Branches no longer share labels, unknown samples or balancing")
    del arrays,batch
    gc.collect()
    queries = queries_from_pairs(train,test)
    if contract["smoke"]:
        queries = queries[:4]
    identity = dict(contract_sha256=contract_sha,seed=seed,fold=fold,split_hashes=split_hashes,
                    models={k:v["sha256"] for k,v in state["models"].items()})
    path,progress_path = folder/"disease_ranks.jsonl",folder/"evaluation.partial.json"
    progress = read_json(progress_path) if progress_path.exists() else dict(identity=identity,completed=0,log_bytes=0,
                    log_sha256=hashlib.sha256(b"").hexdigest(),sums={s.setting_id:{m:0.0 for m in METRICS} for s in definitions()})
    if progress.get("identity") != identity or type(progress.get("completed")) is not int or not 0<=progress["completed"]<=len(queries):
        raise ValueError("Evaluation checkpoint belongs to another seed/fold/model")
    h = hashlib.sha256()
    checked = {s.setting_id:{m:0.0 for m in METRICS} for s in definitions()}
    if progress["log_bytes"]:
        if not path.exists() or path.stat().st_size < progress["log_bytes"]:
            raise ValueError("Saved rank log truncated")
        count = 0
        with path.open("rb") as stream:
            while stream.tell() < progress["log_bytes"]:
                line = stream.readline()
                h.update(line)
                row = json.loads(line)
                if count >= progress["completed"]:
                    raise ValueError("Extra committed rank record")
                d,genes,targets = queries[count]
                if row["seed"] != seed or row["fold"] != fold or row["disease"] != d or set(row["settings"]) != set(checked):
                    raise ValueError("Committed query identity differs")
                for name,block in row["settings"].items():
                    if block["candidate_count"] != len(genes) or set(block["positive_ranks"]) != set(map(str,targets)):
                        raise ValueError("Saved candidate/positive population differs")
                    for m,v in block_metrics(block).items():
                        if m in METRICS:
                            checked[name][m] += v
                count += 1
        if count != progress["completed"] or h.hexdigest() != progress["log_sha256"] or any(
                abs(checked[s][m]-progress["sums"][s][m]) > 2e-12 for s in checked for m in METRICS):
            raise ValueError("Committed rank prefix or metric sums changed")
    elif progress["completed"]:
        raise ValueError("Committed queries lack ranks")
    scorer = None
    if progress["completed"] < len(queries):
        log("building_outer_train_graph for_full_candidate_evaluation")
        scorer = build_final21_scorer(pairs_to_matrix(train,data.association.shape),views,
                                      matrix_rank=contract["matrix_rank"],hypergraph_rank=contract["hypergraph_rank"],seed=schedule["structural_svd"])
    with path.open("r+b" if path.exists() else "w+b") as stream:
        stream.truncate(progress["log_bytes"])
        stream.seek(progress["log_bytes"])
        for i in range(progress["completed"],len(queries)):
            disease,genes,targets = queries[i]
            disease_ids = np.full(len(genes),disease,dtype=np.int64)
            _,x = sirer_input(scorer.pair_features(np.column_stack((genes,disease_ids))),lookup.transform(genes,disease_ids),
                             statements.lookup(genes,disease_ids))
            blocks = {}
            for setting in definitions():
                values = models[setting.setting_id].predict_proba(np.ascontiguousarray(x[:,setting.columns],dtype=np.float32))[:,1].astype(np.float32)
                block = rank_block(values,genes,targets)
                blocks[setting.setting_id] = block
                for m,v in block_metrics(block).items():
                    if m in METRICS:
                        progress["sums"][setting.setting_id][m] += v
            line = (json.dumps(dict(seed=seed,fold=fold,disease=disease,settings=blocks),sort_keys=True)+"\n").encode("utf-8")
            stream.write(line)
            h.update(line)
            progress["completed"] = i+1
            scorer.clear_path_cache()
            if (i+1)%checkpoint_every == 0 or i+1 == len(queries):
                stream.flush()
                os.fsync(stream.fileno())
                progress.update(log_bytes=stream.tell(),log_sha256=h.hexdigest())
                write_json(progress_path,progress)
                log(f"evaluated={i+1}/{len(queries)} checkpoint_saved")
    artifact_names = ["pca.joblib","calibration_inputs.npz","training_state.json","disease_ranks.jsonl","evaluation.partial.json"]
    artifact_names += [s.setting_id+".joblib" for s in definitions()]
    result = dict(version=VERSION,status="complete",contract_sha256=contract_sha,seed=seed,fold=fold,
                  mode="new_seed_all_stochastic_stages",training_performed=True,seed_schedule=schedule,
                  evaluated_diseases=len(queries),candidate_pairs=sum(len(g) for _,g,_ in queries),
                  macro={s:{m:v/len(queries) for m,v in a.items()} for s,a in progress["sums"].items()},
                  artifact_sha256={n:sha256(folder/n) for n in artifact_names},elapsed_seconds=time.perf_counter()-started)
    write_json(folder/"result.json",result)
    log(f"complete full_AP={result['macro']['full']['AP']:.6f} seconds={result['elapsed_seconds']:.1f}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    parser.add_argument("--folds",type=int,default=10)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--checkpoint-every",type=int,default=25)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--lore-lookup",type=Path)
    parser.add_argument("--cache",type=Path,default=ROOT/"data/processed/lore/sirer_statement_cache.npz")
    parser.add_argument("--reference-source",type=Path,default=ROOT/"results/rank256_sparsity_study")
    parser.add_argument("--reference-coverage",type=Path,default=ROOT/"results/rank256_pca_coverage_control")
    parser.add_argument("--fresh-all-seeds",action="store_true",help="Train every requested seed in the current environment; do not import reference ranks")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--check-only",action="store_true",help="Validate files/contracts only; no fitting or prediction")
    args = parser.parse_args()
    if (not 1<=args.folds<=10 or min(args.workers,args.threads,args.checkpoint_every)<1
            or not args.seeds or len(args.seeds)!=len(set(args.seeds))):
        parser.error("Invalid seeds/folds/CPU arguments")
    for seed in args.seeds:
        seed_schedule(seed,10)
    if args.smoke:
        args.folds,args.workers,args.seeds = 1,1,[args.seeds[0]]
    reuse = not args.fresh_all_seeds and not args.smoke and REFERENCE_SEED in args.seeds
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    from .ablation_checkpoint import run_fingerprints
    from .rank256_sirer import MODEL_VERSION,FEATURE_NAMES
    from .lore_features import resolve_lore_lookup
    from .sirer_parameter_sensitivity import contract_digest,exclusive_run_lock,ANCHOR_PARAMS
    from .ndcg_postprocess import read_json
    lookup = resolve_lore_lookup(args.lore_lookup)
    if lookup is None:
        parser.error("Missing pair_embedding_lookup.npz; pass --lore-lookup")
    lookup,cache = lookup.resolve(),args.cache.resolve()
    if not cache.is_file():
        parser.error(f"Missing statement cache: {cache}")
    output = safe_output(ROOT,args.output_dir or ROOT/"results"/(("smoke_" if args.smoke else "")+"rank256_multiseed"),
                         (args.reference_source,args.reference_coverage,ROOT/"results/rank256_layered_ablation_all",ROOT/"results/rank256_sensitivity"))
    print("checking_code_inputs_runtime_and_seed_plan no_training_yet",flush=True)
    fingerprints = run_fingerprints(ROOT,ROOT/"run_py/84_run_rank256_multiseed.py",source_dependencies(),lookup,cache)
    reference = inspect_reference(args.reference_source,args.reference_coverage,fingerprints,args.threads) if reuse else {}
    contract = dict(version=VERSION,model_version=MODEL_VERSION,seeds=args.seeds,smoke=args.smoke,threads=args.threads,
                    matrix_rank=16 if args.smoke else 256,hypergraph_rank=16 if args.smoke else 128,
                    features=list(FEATURE_NAMES),definitions=[s.record() for s in definitions()],anchor_params=ANCHOR_PARAMS,
                    fingerprints=fingerprints,reuse_reference_seed=reuse,
                    reference_source=str(args.reference_source.resolve()) if reuse else None,
                    reference_coverage=str(args.reference_coverage.resolve()) if reuse else None,reference_sha256=reference,
                    candidate_protocol="All genes seen in outer train; filter disease-specific outer-train positives",
                    seed_policy="base+fold-1; rebuild split/SVD/PCA/unknown sampling/balancing/HGB; fixed official folds and public literature",
                    original_result_policy="Never select a seed or replace main-table original metrics")
    digest = contract_digest(contract)
    if (output/"manifest.json").exists():
        saved = read_json(output/"manifest.json")
        if saved.get("contract_sha256") != digest or saved.get("contract") != contract or saved["folds_requested"]>args.folds:
            parser.error("Incompatible run; keep existing files and choose a new --output-dir")
    elif output.exists() and any(output.iterdir()):
        parser.error("Nonempty output directory lacks this experiment's manifest")
    total = len(args.seeds)*args.folds
    reused = args.folds if reuse else 0
    print(f"device=cpu seed_folds={total} reuse_reference={reused} new_seed_folds={total-reused} branches=30/23/14 workers={args.workers} threads={args.threads}",flush=True)
    if args.check_only:
        print("check_only=passed no_training_no_inference",flush=True)
        return
    output.mkdir(parents=True,exist_ok=True)
    with exclusive_run_lock(output):
        write_json(output/"manifest.json",dict(contract=contract,contract_sha256=digest,folds_requested=args.folds,
                                             input_paths=dict(lore_lookup=str(lookup),statement_cache=str(cache))))
        pending = []
        for seed in args.seeds:
            for fold in range(1,args.folds+1):
                folder = output/f"seed_{seed}/fold_{fold:02d}"
                if (folder/"result.json").exists():
                    validate_completed(folder,read_json(folder/"result.json"),digest,seed,fold)
                elif reuse and seed == REFERENCE_SEED:
                    import_reference(seed,fold,output,contract,digest)
                    print(f"imported_frozen_reference seed={seed} fold={fold}",flush=True)
                else:
                    pending.append((seed,fold))
        summarize(output,digest,args.seeds,args.folds,args.smoke)
        def accepted(_):
            report = summarize(output,digest,args.seeds,args.folds,args.smoke)
            print(f"completed_seed_folds={report['seed_folds_completed']}/{total}",flush=True)
        if pending and args.workers == 1:
            init_worker(str(lookup),str(cache),args.threads)
            for seed,fold in pending:
                accepted(run_fold(seed,fold,str(output),contract,digest,args.checkpoint_every))
        elif pending:
            with ProcessPoolExecutor(max_workers=min(args.workers,len(pending)),mp_context=multiprocessing.get_context("spawn"),
                                     initializer=init_worker,initargs=(str(lookup),str(cache),args.threads)) as pool:
                futures = [pool.submit(run_fold,seed,fold,str(output),contract,digest,args.checkpoint_every) for seed,fold in pending]
                try:
                    for future in as_completed(futures):
                        accepted(future.result())
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        print(f"saved={output/'summary.json'}",flush=True)

