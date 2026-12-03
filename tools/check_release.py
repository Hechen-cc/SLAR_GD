"""Read-only validation of the model-and-results distribution."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--hashes",action="store_true");a=p.parse_args();errors=[]
    for name in ("data/processed/hergepred/metadata.json","data/processed/lore/pair_embedding_lookup.npz","results/rank256_final_unknown_rankings/scores.npy"):
        if not (ROOT/name).is_file():errors.append("Restore release assets: "+name)
    for file in list((ROOT/"src").rglob("*.py"))+list((ROOT/"run_py").glob("*.py")):
        tree=ast.parse(file.read_text("utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and (node.module or "").startswith("fair_gda"):errors.append("Unexpected baseline dependency: "+str(file))
    methods=list((ROOT/"results/baselines").glob("*/metrics.json"))
    if len(methods)!=10:errors.append("Require ten comparison-result indexes")
    for file in methods:
        index=json.loads(file.read_text("utf-8"))
        for name in index["metric_sources"].values():
            if not (ROOT/name).is_file():errors.append("Missing result source: "+name)
    if (ROOT/"baselines").exists() or (ROOT/"src/fair_gda").exists():errors.append("Baseline source directories must be absent")
    count=0
    if a.hashes:
        for line in (ROOT/"release/files.sha256").read_text("utf-8").splitlines():
            digest,name=line.split("  ",1);file=ROOT/name
            if not file.is_file() or sha(file)!=digest:errors.append("Checksum mismatch: "+name)
            count+=1
    print(json.dumps(dict(status="failed" if errors else "passed",comparison_result_indexes=len(methods),hashed_files=count,training_performed=False,errors=errors),indent=2))
    return bool(errors)
if __name__=="__main__":sys.exit(main())
