"""Condition-specific ClinVar audit of the frozen external-label experiment.

This verifies the existing label list, without expanding it, selecting by model
performance, fitting a model, or changing any original preparation/result file.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from .ndcg_postprocess import read_json, sha256
from .rank256_external_validation import (
    PAIR_FIELDS, PATHOGENIC, REVIEW_STARS, read_pairs, write_tsv,
)
from .sirer_parameter_sensitivity import atomic_json, exclusive_run_lock


AUDIT_VERSION = "rank256-clinvar-rcv-label-audit-v1"
CONDITION_REVIEW_STARS = {**REVIEW_STARS, "criteria provided, single submitter": 1,
                          "criteria provided, conflicting classifications": 1,
                          "criteria provided, conflicting interpretations": 1}


def parse_vcv_xml(payload):
    """Read RCV-level classifications; VCV-level stars are never inherited."""
    root = ET.fromstring(payload)
    if root.tag != "ClinVarResult-Set" or root.find(".//ERROR") is not None:
        raise ValueError("Not a successful ClinVar VCV XML response")
    records = {}
    for archive in root.findall("VariationArchive"):
        vid = archive.get("VariationID")
        if not vid or vid in records:
            raise ValueError("Missing or duplicate VariationID in API response")
        classified = archive.find("ClassifiedRecord")
        genes = set()
        rcvs = []
        if classified is not None:
            for gene in classified.findall("./SimpleAllele/GeneList/Gene"):
                genes.add((gene.get("GeneID"), gene.get("Symbol")))
            for rcv in classified.findall("./RCVList/RCVAccession"):
                conditions = [
                    {"database": node.get("DB"), "id": node.get("ID"),
                     "name": (node.text or "").strip()}
                    for node in rcv.findall("./ClassifiedConditionList/ClassifiedCondition")
                ]
                germline = rcv.find("./RCVClassifications/GermlineClassification")
                review = germline.findtext("ReviewStatus", "").strip() if germline is not None else ""
                description = germline.find("Description") if germline is not None else None
                rcvs.append({
                    "accession": rcv.get("Accession"), "version": rcv.get("Version"),
                    "conditions": conditions, "germline_classification":
                    (description.text or "").strip() if description is not None else "",
                    "review_status": review,
                    "review_stars": CONDITION_REVIEW_STARS.get(review.lower(), 0),
                    "date_last_evaluated": description.get("DateLastEvaluated") if description is not None else None,
                })
        records[vid] = {
            "variation_id": vid, "vcv_accession": archive.get("Accession"),
            "vcv_version": archive.get("Version"), "record_status": archive.findtext("RecordStatus"),
            "date_last_updated": archive.get("DateLastUpdated"),
            "genes": sorted(genes), "rcvs": rcvs,
        }
    return records


def verify_pair(pair, records):
    """Require at least one exact single-condition, >=2-star germline P/LP RCV."""
    supporting, checks = [], []
    wanted_gene = (str(pair["gene_id"]), pair["gene_symbol"])
    for vid in pair["variation_ids"].split(";"):
        if vid not in records:
            raise ValueError(f"Missing API response for original supporting variant {vid}")
        record = records[vid]
        gene_match = {tuple(gene) for gene in record["genes"]} == {wanted_gene}
        current = record["record_status"] == "current"
        matches = []
        for rcv in record["rcvs"]:
            conditions = rcv["conditions"]
            if (len(conditions) == 1 and conditions[0]["database"] in {"MedGen", "UMLS"}
                    and conditions[0]["id"] == pair["disease_id"]):
                passed = (gene_match and current and rcv["review_stars"] >= 2
                          and rcv["germline_classification"].lower() in PATHOGENIC)
                match = {**rcv, "variation_id": vid, "gene_match": gene_match,
                         "current_record": current, "passed": passed}
                matches.append(match)
                if passed:
                    supporting.append(match)
        checks.append({"variation_id": vid, "gene_match": gene_match, "current_record": current,
                       "exact_condition_rcvs": matches, "rcv_count": len(record["rcvs"])})
    return {"disease_id": pair["disease_id"], "gene_symbol": pair["gene_symbol"],
            "gene_id": pair["gene_id"], "passed": bool(supporting),
            "supporting_rcvs": supporting, "variant_checks": checks}


def fetch_vcv_batches(variation_ids, cache_dir, batch_size=20, offline=False):
    """Cache complete official XML and receipts; partial/error replies fail closed."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(set(variation_ids), key=int)
    result = {}
    for begin in range(0, len(ids), batch_size):
        selected = ids[begin:begin + batch_size]
        token = hashlib.sha256(",".join(selected).encode("ascii")).hexdigest()[:20]
        path = cache_dir / f"vcv_{token}.xml"
        receipt_path = path.with_suffix(".receipt.json")
        if path.exists() and receipt_path.exists():
            receipt = read_json(receipt_path)
            if receipt["requested_variation_ids"] != selected or receipt["sha256"] != sha256(path):
                raise ValueError("Cached official XML differs from its receipt")
            payload = path.read_bytes()
        else:
            if offline:
                raise FileNotFoundError(f"Missing official XML cache: {path}")
            query = urllib.parse.urlencode({"db": "clinvar", "id": ",".join(selected),
                                            "rettype": "vcv", "is_variationid": "true", "retmode": "xml"})
            url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + query
            request = urllib.request.Request(url, headers={"User-Agent": "HGB-LORE-GDA condition-specific label audit"})
            error = None
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=45) as response:
                        payload, headers = response.read(), dict(response.headers)
                    parsed = parse_vcv_xml(payload)
                    if set(parsed) != set(selected):
                        raise ValueError("ClinVar returned an incomplete variation batch")
                    error = None
                    break
                except (OSError, ValueError, ET.ParseError) as exc:
                    error = exc
                    time.sleep(1 + attempt)
            if error is not None:
                raise ValueError(f"Official ClinVar fetch failed; cache is resumable: {error}")
            temporary = path.with_suffix(".xml.tmp")
            temporary.write_bytes(payload)
            temporary.replace(path)
            atomic_json(receipt_path, {
                "url": url, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "response_headers": headers, "requested_variation_ids": selected,
                "bytes": len(payload), "sha256": sha256(path),
            })
            time.sleep(.4)
        parsed = parse_vcv_xml(payload)
        if set(parsed) != set(selected):
            raise ValueError("Cached XML does not contain exactly the requested variations")
        result.update(parsed)
        print(f"condition_specific_variants_verified={len(result)}/{len(ids)}", flush=True)
    return result


def audit_external_labels(prepared_dir, audit_dir, verified_dir, *, offline=False):
    """Write a new, verified subset of the original labels; never overwrite v1."""
    prepared_dir, audit_dir, verified_dir = map(Path, (prepared_dir, audit_dir, verified_dir))
    if len({p.resolve() for p in (prepared_dir, audit_dir, verified_dir)}) != 3:
        raise ValueError("Original preparation, audit and verified output must use different directories")
    original = read_json(prepared_dir / "manifest.json")
    for name, digest in original["output_sha256"].items():
        if sha256(prepared_dir / name) != digest:
            raise ValueError(f"Original prepared data changed: {name}")
    pairs = read_pairs(prepared_dir / "external_pairs.tsv.gz")
    audit_dir.mkdir(parents=True, exist_ok=True)
    identity = {"audit_version": AUDIT_VERSION,
                "original_prepared_manifest_sha256": sha256(prepared_dir / "manifest.json"),
                "audit_source_sha256": sha256(Path(__file__))}
    with exclusive_run_lock(audit_dir):
        manifest_path = audit_dir / "audit_manifest.json"
        if manifest_path.exists() and read_json(manifest_path) != identity:
            raise ValueError("Audit source or original data changed; use a new audit directory")
        atomic_json(manifest_path, identity)
        records = fetch_vcv_batches(
            [vid for pair in pairs for vid in pair["variation_ids"].split(";")],
            audit_dir / "official_xml", offline=offline)
        checks = [verify_pair(pair, records) for pair in pairs]
        atomic_json(audit_dir / "condition_specific_checks.json", {"identity": identity, "pairs": checks})
        accepted_keys = {(c["disease_id"], c["gene_symbol"]): c for c in checks if c["passed"]}
        counts = {"original_pairs": len(pairs), "original_diseases": len({p["disease_id"] for p in pairs}),
                  "supporting_variants": len(records), "confirmed_pairs": len(accepted_keys),
                  "removed_pairs": sum(not c["passed"] for c in checks),
                  "confirmed_diseases": len({key[0] for key in accepted_keys})}
        atomic_json(audit_dir / "label_summary.json", {**identity, **counts,
                    "removed": [{"disease_id": c["disease_id"], "gene_symbol": c["gene_symbol"]}
                                for c in checks if not c["passed"]]})
        if not accepted_keys:
            raise ValueError("No original labels meet condition-specific review requirements")
        verified_dir.mkdir(parents=True, exist_ok=True)
        if (verified_dir / "manifest.json").exists():
            raise FileExistsError("Verified preparation exists; preserve it and use its saved results")
        accepted = []
        for pair in pairs:
            key = (pair["disease_id"], pair["gene_symbol"])
            if key not in accepted_keys:
                continue
            supports = accepted_keys[key]["supporting_rcvs"]
            accepted.append({**pair, "variation_ids": ";".join(sorted({s["variation_id"] for s in supports}, key=int)),
                             "max_review_stars": max(s["review_stars"] for s in supports)})
        write_tsv(verified_dir / "external_pairs.tsv.gz", accepted, PAIR_FIELDS)
        audit_rows = read_pairs(prepared_dir / "pair_audit.tsv.gz")
        for row in audit_rows:
            key = (row["disease_id"], row["gene_symbol"])
            if row["eligibility"] == "eligible" and key not in accepted_keys:
                row["eligibility"] = "condition_specific_review_not_confirmed"
        write_tsv(verified_dir / "pair_audit.tsv.gz", audit_rows, tuple(audit_rows[0]))
        (verified_dir / "exposure_indices.npz").write_bytes((prepared_dir / "exposure_indices.npz").read_bytes())
        manifest = deepcopy(original)
        manifest["identity"].update({"label_verification": "exact single-condition RCV germline P/LP >=2 stars",
                                     "audit_identity": identity})
        manifest["counts"].update({"eligible_pairs": len(accepted),
                                    "condition_specific_review_not_confirmed_pairs": counts["removed_pairs"]})
        direct = Counter()
        for row in audit_rows:
            if row["eligibility"] == "eligible":
                direct[bool(int(row["has_lore_vector"]) or int(row["has_statement"]))] += 1
        manifest["counts"].update({"eligible_direct_literature_pairs": direct[True],
                                    "eligible_no_direct_literature_pairs": direct[False]})
        manifest["output_sha256"] = {name: sha256(verified_dir / name) for name in original["output_sha256"]}
        manifest["label_audit"] = {**identity, **counts, "full_details": str(audit_dir.resolve()),
            "selection": "subset of original 126 pairs; condition-specific verification independent of model ranks",
            "snapshot": "original tabular snapshot plus separately dated official VCV XML retrieval receipts"}
        manifest["scope"] = "condition-confirmed cross-database labels; fixed literature resources; no temporal-cutoff claim"
        atomic_json(verified_dir / "manifest.json", manifest)
        print(json.dumps(counts, ensure_ascii=False), flush=True)
        print(f"verified_prepared={verified_dir}", flush=True)
        return counts
