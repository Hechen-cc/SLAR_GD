"""Source-bound MalaCards/CGC annotations for the frozen current-model cases."""
from __future__ import annotations

import csv
import gzip
import io
from pathlib import Path, PurePosixPath
import tarfile


GENE_CATEGORIES = {"Protein Coding", "RNA Gene", "Pseudogene"}
VERIFIED_SYMBOL_REPLACEMENTS = {"FPEVF": "DEPDC5"}


def read_malacards(path: Path):
    text = path.read_text(encoding="utf-8-sig")
    header = text.find("Symbol,Description,")
    if header < 0:
        raise ValueError("MalaCards原始表缺少Symbol/Description表头")
    reader = csv.DictReader(io.StringIO(text[header:]))
    required = {"Symbol", "Description", "Category", "Assoc. Score", "Molecular", "Variants", "References"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("MalaCards原始表字段不完整")
    raw = list(reader)
    rows = [r for r in raw if r.get("Category") in GENE_CATEGORIES]
    if not rows or len({r["Symbol"] for r in rows}) != len(rows):
        raise ValueError("MalaCards表为空或包含重复基因")
    return rows, {"gene_rows": len(rows), "excluded_non_gene_rows": len(raw)-len(rows),
                  "elite_field_present": any("elite" in name.lower() for name in reader.fieldnames)}


def read_cgc_tar(path: Path):
    """Read regular archive members in memory, never extract arbitrary paths."""
    members = {}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            name = PurePosixPath(member.name)
            if (name.is_absolute() or ".." in name.parts or "\\" in member.name
                    or not member.isfile() or name.name in members):
                raise ValueError("CGC归档包含不支持的路径、链接或重复文件")
            with archive.extractfile(member) as handle:
                members[name.name] = handle.read()
    files = [name for name in members if name.endswith(".tsv.gz") and "CancerGeneCensus" in name]
    if len(files) != 1:
        raise ValueError("CGC归档中需要恰好一份完整CancerGeneCensus TSV")
    name = files[0]
    data = gzip.decompress(members[name])
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t"))
    required = {"GENE_SYMBOL", "COSMIC_GENE_ID", "TIER", "SYNONYMS"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("CGC TSV字段不匹配")
    if len({row["GENE_SYMBOL"] for row in rows}) != len(rows):
        raise ValueError("CGC存在重复正式基因符号")
    members[name.removesuffix(".gz")] = data
    return rows, members


def annotate_case_rows(candidates: list[dict], malacards: dict[str, list[dict]], cgc: list[dict]):
    mc_index = {key: {row["Symbol"]: row for row in rows} for key, rows in malacards.items()}
    cgc_index = {row["GENE_SYMBOL"]: row for row in cgc}
    output = []
    for original in candidates:
        row = dict(original)
        symbol = row["gene_symbol"]
        normalized = VERIFIED_SYMBOL_REPLACEMENTS.get(symbol, symbol)
        mc = mc_index[row["case_name"]].get(normalized)
        matched = cgc_index.get(normalized)
        method = "official_symbol" if matched else "not_found"
        if matched is None:
            alternatives = [r for r in cgc if normalized in {v.strip() for v in r["SYNONYMS"].split(",")}]
            if len(alternatives) > 1:
                raise ValueError(f"CGC别名不唯一，需要核查：{normalized}")
            if alternatives:
                matched, method = alternatives[0], "unique_exported_synonym"
        row.update({"normalized_gene_symbol": normalized,
            "malacards_member": int(mc is not None), "malacards_symbol": mc["Symbol"] if mc else "",
            "malacards_match_method": "verified_replacement" if mc and normalized != symbol else "exact_symbol" if mc else "not_found",
            "malacards_association_score": mc["Assoc. Score"] if mc else "",
            "malacards_references": mc["References"] if mc else "",
            "malacards_elite": "", "elite_status": "not_exported_not_inferred",
            "cosmic_cgc_member": int(matched is not None),
            "cosmic_cgc_symbol": matched["GENE_SYMBOL"] if matched else "",
            "cosmic_cgc_id": matched["COSMIC_GENE_ID"] if matched else "",
            "cosmic_cgc_tier": matched["TIER"] if matched else "",
            "cosmic_cgc_match_method": method,
            "novelty_eligible_after_verified_symbol_audit": int(symbol != "FPEVF"),
        })
        output.append(row)
    return output
