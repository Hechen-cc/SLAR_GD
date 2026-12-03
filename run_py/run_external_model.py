"""Generate final-model external-cohort scores using the frozen sampling protocol."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=20260926)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    import numpy as np
    data=ROOT/"data/validation/rank256_external_comparison"
    required=[data/"anchor_metadata.json",data/"cohort.npz",data/"exposure_indices.npz"]
    if not all(x.is_file() for x in required):p.error("Restore the release data assets first")
    if a.check_only:
        print("EXTERNAL_INPUTS_OK; no model execution")
        return
    if a.output_dir.exists():p.error("Choose a new output directory")
    a.output_dir.mkdir(parents=True)
    from threadpoolctl import threadpool_limits
    from mfgh_gda.external_training import train_rank256,atomic_npz
    anchor=json.loads((data/"anchor_metadata.json").read_text("utf-8"))
    with np.load(data/"cohort.npz",allow_pickle=False) as z:indices=z["disease_indices"]
    with threadpool_limits(limits=a.threads):
        names,score,history=train_rank256(root=ROOT,seed=a.seed,threads=a.threads,folder=a.output_dir,
                                          anchor=anchor,exposure_path=data/"exposure_indices.npz",smoke=False)
        scores=np.stack([score(int(d)) for d in indices],axis=1)
    atomic_npz(a.output_dir/"predictions.npz",scores=scores,disease_indices=indices,
               model_names=np.array(names),seed=np.array(a.seed))

if __name__=="__main__":main()
