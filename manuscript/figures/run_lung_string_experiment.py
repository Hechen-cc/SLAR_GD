"""Reproducible post-ranking STRING analysis; no model training or rescoring.

Primary: functional links >=400. Sensitivity: physical links >=700.
Nulls: 10,000 size-20 samples from mapped, sortable unknown lung genes,
uniformly or matched on full-network degree in power-of-two strata.
All nodes (including isolates) are retained. No STRING enrichment P value
is substituted for an empirical permutation distribution.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/string/v12.5"
OUT = ROOT / "results/final_sirer_case_study/ppi_network/string_experiment"
FIG = Path(__file__).resolve().parent
INPUT = OUT.parent
FILES = {kind: RAW / f"9606.{kind}.v12.5.txt.gz" for kind in (
    "protein.info", "protein.aliases", "protein.links", "protein.physical.links")}
GREEN, BLUE, PURPLE = "#9ACD7B", "#8CB9DE", "#9274B3"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def ensure_sources():
    import requests
    RAW.mkdir(parents=True, exist_ok=True)
    for kind, path in FILES.items():
        if path.exists(): continue
        url = f"https://stringdb-downloads.org/download/{kind}.v12.5/{path.name}"
        print(f"downloading={url}", flush=True)
        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with path.with_suffix(".part").open("wb") as f:
                for block in response.iter_content(1024 * 1024): f.write(block)
        path.with_suffix(".part").replace(path)


def map_genes(genes):
    proteins, preferred = [], defaultdict(set)
    with gzip.open(FILES["protein.info"], "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            protein = row["#string_protein_id"]
            proteins.append(protein)
            preferred[row["preferred_name"]].add(protein)
    aliases = defaultdict(set)
    needed = set(genes) - set(preferred)
    with gzip.open(FILES["protein.aliases"], "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            protein, alias, _ = line.rstrip("\n").split("\t", 2)
            if alias in needed: aliases[alias].add(protein)
    mapping, records = {}, []
    for gene in genes:
        choices = preferred.get(gene, set())
        method = "preferred_name"
        if not choices:
            choices, method = aliases.get(gene, set()), "unique_exact_alias"
        if len(choices) == 1:
            mapping[gene] = next(iter(choices))
            status = "mapped"
        else:
            status = "ambiguous" if choices else "unmapped"
        records.append({"gene": gene, "status": status, "method": method,
                        "string_id": mapping.get(gene, ""),
                        "possible_ids": ";".join(sorted(choices))})
    return proteins, mapping, records


def load_graph(path, protein_index, threshold):
    n = len(protein_index)
    def keys():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            next(f)
            for line in f:
                left, right, score = line.split()
                if int(score) < threshold: continue
                a, b = protein_index[left], protein_index[right]
                if a < b: yield a * n + b
    edges = np.unique(np.fromiter(keys(), dtype=np.int64))
    degree = np.bincount(np.r_[edges // n, edges % n], minlength=n)
    return edges, degree


def count_links(samples, edges, n):
    pairs = np.triu_indices(samples.shape[1], k=1)
    a, b = samples[:, pairs[0]], samples[:, pairs[1]]
    keys = np.minimum(a, b) * n + np.maximum(a, b)
    pos = np.searchsorted(edges, keys)
    return ((pos < len(edges)) & (edges[np.minimum(pos, len(edges)-1)] == keys)).sum(axis=1)


def sample_controls(pool, observed, degree, repeats, seed):
    rng = np.random.default_rng(seed)
    k = len(observed)
    uniform = np.stack([rng.choice(pool, k, replace=False) for _ in range(repeats)])
    # Exact zero-degree matching; degree d>=1 is stratified as [2^j,2^(j+1)-1].
    strata = np.zeros_like(degree)
    nonzero = degree > 0
    strata[nonzero] = np.floor(np.log2(degree[nonzero])).astype(int) + 1
    demand = Counter(strata[observed].tolist())
    pools = {s: pool[strata[pool] == s] for s in demand}
    for s, count in demand.items():
        if len(pools[s]) < count: raise ValueError(f"Insufficient degree stratum {s}")
    matched = np.stack([np.concatenate([rng.choice(pools[s], count, replace=False)
                         for s, count in sorted(demand.items())]) for _ in range(repeats)])
    details = [{"stratum": int(s), "degree_min": 0 if s == 0 else 2**(s-1),
                "degree_max": 0 if s == 0 else 2**s-1,
                "observed_count": int(count), "background_count": len(pools[s])}
               for s, count in sorted(demand.items())]
    return uniform, matched, details


def null_summary(values, observed):
    exceed = int(np.count_nonzero(values >= observed))
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "min": int(values.min()), "max": int(values.max()),
            "quantile_025_975": np.quantile(values, [.025, .975]).tolist(),
            "exceedances": exceed, "repeats": len(values),
            "p_empirical": (1 + exceed) / (1 + len(values)),
            "p_definition": "(1 + count(null >= observed)) / (1 + repeats)"}


def extract_case_edges(edges, n, names, mapping, protein_index):
    reverse = {protein_index[mapping[g]]: g for g in names}
    mask = np.isin(edges // n, list(reverse)) & np.isin(edges % n, list(reverse))
    return sorted(tuple(sorted((reverse[int(e // n)], reverse[int(e % n)]))) for e in edges[mask])


def imported_edges(path, threshold):
    alias = {"PRKN": "PARK2"}
    result = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if float(r["combined_score"]) * 1000 < threshold: continue
            a, b = alias.get(r["#node1"], r["#node1"]), alias.get(r["node2"], r["node2"])
            if a != b: result.add(tuple(sorted((a,b))))
    return result


def network_panel(ax, predicted, known, edges):
    names = predicted + known
    degree = Counter(g for edge in edges for g in edge)
    # Concentric shells keep all 34 nodes readable and avoid suggesting a false overlap.
    ordered = sorted(names, key=lambda g: (-degree[g], g))
    inner, outer = ordered[:10], ordered[10:]
    positions = {}
    for members, radius, shift in ((inner,.43,0), (outer,.96,.07)):
        for i,g in enumerate(members):
            angle = np.pi/2 + shift + 2*np.pi*i/len(members)
            positions[g] = (radius*np.cos(angle), radius*np.sin(angle))
    for a,b in edges:
        x,y = positions[a],positions[b]
        ax.plot([x[0],y[0]],[x[1],y[1]],color="#9586B5",alpha=.31,lw=.50,zorder=1)
    for gene,(x,y) in positions.items():
        ax.add_patch(Circle((x,y),.087,facecolor=GREEN if gene in predicted else BLUE,
                           edgecolor="white",lw=.8,zorder=3))
        ax.text(x,y,gene,ha="center",va="center",fontsize=7.8 if len(gene)<=6 else 6.4,
                color="#263344",zorder=4)
    ax.add_patch(Circle((0,0),1.085,fill=False,edgecolor="#D8BC70",ls=(0,(4,3)),lw=.9))
    ax.set(xlim=(-1.15,1.15),ylim=(-1.2,1.17),aspect="equal")
    ax.axis("off")
    handles = [Line2D([],[],ls="",marker="o",markersize=9,color=c,label=label)
               for c,label in ((GREEN,"Predicted unknown genes (20)"),(BLUE,"Known lung-cancer genes (14)"))]
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.02),
              frameon=False,fontsize=8.3,handletextpad=.3,ncol=1,labelspacing=.55)


def histogram_panel(ax, analysis, samples, title=None, include_matched=True, font_scale=1.0):
    observed = analysis["unknown_internal_edges"]
    uniform, matched = samples
    maximum = max(observed, int(matched.max()), int(uniform.max()))
    bins = np.arange(-.5, maximum+2, 1)
    hist, _ = np.histogram(uniform,bins=bins)
    ax.bar(np.arange(len(hist)),hist/len(uniform),width=1,color="#CFC0E0",alpha=.9,
           linewidth=0,label="Random: equal size",align="center")
    ax.plot(np.arange(len(hist)),hist/len(uniform),color=PURPLE,lw=1.25)
    if include_matched:
        mhist,_=np.histogram(matched,bins=bins)
        ax.step(np.arange(len(mhist)),mhist/len(matched),where="mid",color="#6F9E9F",
                lw=1.3,label="Random: degree matched")
    top=max(hist.max()/len(uniform),np.histogram(matched,bins=bins)[0].max()/len(matched))*1.25
    ax.set_ylim(0,top)
    ax.set_xlim(-1,maximum+max(4,maximum*.08))
    ax.annotate("",xy=(observed,top*.035),xytext=(observed,top*.30),
                arrowprops={"arrowstyle":"-|>","color":"#347BAA","lw":2,"mutation_scale":14})
    def ptext(p): return f"{p:.3g}"
    label=(f"Observed: {observed} links\n"
           f"Equal-size P = {ptext(analysis['uniform']['p_empirical'])}\n"
           f"Degree-matched P = {ptext(analysis['degree_matched']['p_empirical'])}")
    ax.text(.97,.69,label,transform=ax.transAxes,ha="right",va="top",fontsize=9.1*font_scale,
            linespacing=1.5,color="#263344")
    ax.set_xlabel("Number of links among 20 genes",fontsize=10*font_scale)
    ax.set_ylabel("Proportion",fontsize=10*font_scale)
    ax.legend(frameon=False,loc="upper right",fontsize=8.4*font_scale)
    if title: ax.set_title(title,loc="left",fontsize=11*font_scale,pad=10)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#777777")
    ax.tick_params(labelsize=8.5*font_scale,length=3)


def save_figure(fig, name):
    fig.savefig(FIG / f"{name}.pdf",bbox_inches="tight",pad_inches=.10)
    fig.savefig(FIG / f"{name}.png",bbox_inches="tight",pad_inches=.10,dpi=260)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--permutations",type=int,default=10000)
    parser.add_argument("--seed",type=int,default=20261020)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    ensure_sources()
    predicted=(INPUT/"lung_unknown_top20.txt").read_text(encoding="utf-8").split()
    known=(INPUT/"lung_known_hergepred14.txt").read_text(encoding="utf-8").split()
    if len(predicted)!=20 or set(predicted)&set(known): raise ValueError("Invalid case lists")
    metadata=json.loads((ROOT/"data/processed/hergepred/metadata.json").read_text(encoding="utf-8"))
    matrix=sparse.load_npz(ROOT/"data/processed/hergepred/association.npz").tocsc()
    disease_index=metadata["diseases"].index("C0007120")
    source_known={metadata["genes"][i] for i in matrix[:,disease_index].nonzero()[0]}
    if set(known)!=source_known: raise ValueError("Known list differs from benchmark")
    proteins,mapping,records=map_genes(metadata["genes"])
    index={p:i for i,p in enumerate(proteins)}
    for gene in predicted+known:
        if gene not in mapping: raise ValueError(f"Case gene mapping failed: {gene}")
    if len({mapping[g] for g in predicted+known})!=len(predicted+known):
        raise ValueError("Many-to-one mapping among case genes")
    background=[g for g in metadata["genes"] if g not in known]
    pool=np.array(sorted({index[mapping[g]] for g in background if g in mapping}),dtype=np.int64)
    obs=np.array([index[mapping[g]] for g in predicted],dtype=np.int64)
    with (OUT/"gene_mapping.tsv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),delimiter="\t")
        writer.writeheader(); writer.writerows(records)
    summary={"disease":"C0007120","string_version":"12.5","species":9606,
             "predicted_unknown_genes":predicted,"known_hergepred_genes":known,
             "overlap":[],"added_nodes":0,"retain_isolates":True,
             "background_definition":"All model-sortable unknown lung genes, uniquely mapped to STRING; unique proteins; includes observed candidates",
             "candidate_background_genes":len(background),"background_unique_string_proteins":len(pool),
             "mapping_status_counts":dict(Counter(r["status"] for r in records)),
             "background_mapping_failures":[g for g in background if g not in mapping],
             "degree_matching":"Full-human-network degree, bins: 0, 1, 2-3, 4-7, ...; exact stratum counts, without replacement within each draw",
             "seed":args.seed,"permutations":args.permutations,
             "input_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in (
                 INPUT/"lung_unknown_top20.txt", INPUT/"lung_known_hergepred14.txt",
                 ROOT/"data/processed/hergepred/metadata.json",
                 ROOT/"data/processed/hergepred/association.npz")},
             "raw_sources":{k:{"path":str(p.relative_to(ROOT)),"sha256":sha256(p),
                 "url":f"https://stringdb-downloads.org/download/{k}.v12.5/{p.name}"} for k,p in FILES.items()},
             "analyses":{}}
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"ps.fonttype":42})
    all_samples,all_edges={},{}
    for offset,(label,kind,threshold,uploaded_name) in enumerate((
        ("functional_400","protein.links",400,"string_interactions_34_nodes.tsv"),
        ("physical_700","protein.physical.links",700,"string_physical_interactions_short_34_nodes.tsv"))):
        print(f"loading={label}",flush=True)
        edges,degree=load_graph(FILES[kind],index,threshold)
        observed=int(count_links(obs[None,:],edges,len(proteins))[0])
        case_edges=extract_case_edges(edges,len(proteins),predicted+known,mapping,index)
        case_degree=Counter(g for edge in case_edges for g in edge)
        uploaded=Path(r"D:\Downloads")/uploaded_name
        consistency={"uploaded_file_present":uploaded.exists()}
        if uploaded.exists():
            imported=imported_edges(uploaded,threshold)
            consistency.update({"uploaded_sha256":sha256(uploaded),
                                "identical_edge_set":imported==set(case_edges),
                                "only_in_uploaded":sorted(imported-set(case_edges)),
                                "only_in_download":sorted(set(case_edges)-imported)})
            (OUT/uploaded_name).write_bytes(uploaded.read_bytes())
            if imported!=set(case_edges): raise ValueError(f"Uploaded edges differ: {consistency}")
        uniform,matched,strata=sample_controls(pool,obs,degree,args.permutations,args.seed+offset)
        uniform_counts=count_links(uniform,edges,len(proteins))
        matched_counts=count_links(matched,edges,len(proteins))
        np.savez_compressed(OUT/f"{label}_null_samples.npz",uniform_counts=uniform_counts,
            degree_matched_counts=matched_counts,uniform_samples=uniform,degree_matched_samples=matched,
            protein_ids=np.array(proteins),observed=obs,background=pool)
        analysis={"network_type":label.split('_')[0],"score_threshold":threshold,
                  "human_network_nodes":len(proteins),"human_network_edges":len(edges),
                  "case_nodes":len(predicted+known),"case_edges":len(case_edges),
                  "case_isolates":[g for g in predicted+known if case_degree[g]==0],
                  "unknown_internal_edges":observed,
                  "candidate_known_cross_edges":sum((a in predicted)!=(b in predicted) for a,b in case_edges),
                  "uniform":null_summary(uniform_counts,observed),
                  "degree_matched":null_summary(matched_counts,observed),
                  "degree_strata":strata,"uploaded_consistency":consistency,
                  "mean_full_network_degree":{"observed":float(degree[obs].mean()),
                      "uniform":float(degree[uniform].mean()),"degree_matched":float(degree[matched].mean())}}
        summary["analyses"][label]=analysis
        all_samples[label]=(uniform_counts,matched_counts); all_edges[label]=case_edges
        with (OUT/f"{label}_34_node_edges.tsv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.writer(f,delimiter="\t"); writer.writerow(["gene1","gene2"]);writer.writerows(case_edges)
        print(json.dumps({"analysis":label,"observed":observed,"uniform":analysis["uniform"],
                          "degree_matched":analysis["degree_matched"]}),flush=True)
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(6.2,6.5))
    network_panel(ax,predicted,known,all_edges["functional_400"])
    save_figure(fig,"lung_string_functional_network")
    fig,ax=plt.subplots(figsize=(5.6,4.4))
    histogram_panel(ax,summary["analyses"]["functional_400"],all_samples["functional_400"])
    fig.tight_layout();save_figure(fig,"lung_string_random_controls")
    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    for ax,(key,title) in zip(axs,(("functional_400","Functional network (score >= 0.400)"),
                                 ("physical_700","Physical network (score >= 0.700)"))):
        histogram_panel(ax,summary["analyses"][key],all_samples[key],title)
    fig.tight_layout();save_figure(fig,"lung_string_sensitivity")
    fig,axs=plt.subplots(1,2,figsize=(12.5,6),gridspec_kw={"width_ratios":[1.1,1]})
    network_panel(axs[0],predicted,known,all_edges["functional_400"])
    histogram_panel(axs[1],summary["analyses"]["functional_400"],all_samples["functional_400"])
    axs[0].text(-.02,1.01,"b",transform=axs[0].transAxes,fontsize=17,fontweight="bold")
    axs[1].text(-.10,1.01,"c",transform=axs[1].transAxes,fontsize=17,fontweight="bold")
    fig.tight_layout();fig.savefig(FIG/"lung_string_bc_preview.png",dpi=220,bbox_inches="tight");plt.close(fig)
    print(f"saved={OUT/'summary.json'}",flush=True)


if __name__=="__main__": main()
