"""Read saved MalaCards gene-table stars; never execute embedded page scripts."""
from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


class GeneTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.stack = []
        self.rows = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "table" and (self.depth or attrs.get("id") == "RelatedGenes_RelatedGenes_table"):
            self.depth += 1
        if not self.depth:
            return
        if tag == "tr":
            self.stack.append({"cell": -1, "symbol": "", "elite": False, "capture": False})
        if not self.stack:
            return
        row = self.stack[-1]
        if tag == "td":
            row["cell"] += 1
        if tag == "a" and row["cell"] == 1 and not row["symbol"]:
            link = urlsplit(attrs.get("href", ""))
            row["capture"] = (link.hostname == "www.genecards.org"
                              and link.path.startswith("/card/") and not link.query and not link.fragment)
        if tag == "sup" and row["cell"] == 1 and attrs.get("title") == "Elite association":
            row["elite"] = True

    def handle_data(self, text):
        if self.stack and self.stack[-1]["capture"]:
            self.stack[-1]["symbol"] += text

    def handle_endtag(self, tag):
        if self.stack and tag == "a":
            self.stack[-1]["capture"] = False
        if self.depth and tag == "tr" and self.stack:
            row = self.stack.pop()
            if row["symbol"].strip():
                self.rows.append({"Symbol": row["symbol"].strip(), "IsElite": row["elite"]})
        if self.depth and tag == "table":
            self.depth -= 1


def read_saved_gene_page(path: Path):
    text = path.read_text(encoding="utf-8-sig")
    saved_url = re.search(r"saved from url=\(\d+\)(https://www\.malacards\.org/card/[^\s]+)", text)
    total = re.search(r"<li>([\d,]+) genes associated with [^<]+</li>", text)
    elites = re.search(r"<li>([\d,]+) with high evidence \(Elite gene associations\)</li>", text)
    release = re.search(r"Version\s+[\d.]+\s+Build\s+[A-Za-z]+\s+\d+,\s+\d{4}", text)
    marker = 'window.tableConf["RelatedGenes_RelatedGenes_table"].data = '
    if not all((saved_url, total, elites, release)) or text.count(marker) != 1:
        raise ValueError("MalaCards页面缺少唯一基因表、来源或版本/完整性信息")
    initial, _ = json.JSONDecoder().raw_decode(text[text.index(marker) + len(marker):])
    parser = GeneTable()
    parser.feed(text)
    rows = parser.rows
    if not rows or len({r["Symbol"] for r in rows}) != len(rows):
        raise ValueError("保存的MalaCards基因表为空或有重复符号")
    expected_total = int(total.group(1).replace(",", ""))
    if initial["recordsTotal"] != expected_total:
        raise ValueError("基因JSON与页面汇总总数不一致")
    # Initial JSON can remain at ten records after the user changes the visible
    # page to 100 records or moves to page two. Read the current DOM, not this cache.
    index = {r["Symbol"]: r["IsElite"] for r in rows}
    for row in initial["data"]:
        if type(row["IsElite"]) is not bool:
            raise ValueError("IsElite必须是网页的布尔字段")
        if row["Symbol"] in index and index[row["Symbol"]] != row["IsElite"]:
            raise ValueError("当前基因行星号与内嵌JSON冲突")
    return {"card_path": urlsplit(saved_url.group(1)).path,
            "release": release.group(0), "total_genes": expected_total,
            "total_elite": int(elites.group(1).replace(",", "")),
            "initial_json_rows": len(initial["data"]), "rows": rows}


def resolve_elite_flags(pages: list[dict], csv_rows: list[dict]):
    """Assign absent stars only after capturing the card's entire Elite set."""
    if not pages:
        raise ValueError("至少需要一页带星号的保存网页")
    first = pages[0]
    symbols = {r["Symbol"] for r in csv_rows}
    if len(symbols) != len(csv_rows) or len(symbols) != first["total_genes"]:
        raise ValueError("完整CSV与网页的基因总数不一致")
    observed = {}
    for page in pages:
        if any(page[k] != first[k] for k in ("card_path", "release", "total_genes", "total_elite")):
            raise ValueError("不能拼接不同疾病或版本的网页")
        for row in page["rows"]:
            gene, elite = row["Symbol"], row["IsElite"]
            if gene not in symbols:
                raise ValueError("网页基因不在同一快照的完整CSV中")
            if gene in observed and observed[gene] != elite:
                raise ValueError("不同网页中同一基因的Elite标记冲突")
            observed[gene] = elite
    elite = {g for g, flag in observed.items() if flag}
    if len(elite) != first["total_elite"]:
        raise ValueError(f"Elite未集齐：{len(elite)}/{first['total_elite']}；不能把未见基因标成非Elite")
    return {g: int(g in elite) for g in symbols}, {
        "card_path": first["card_path"], "release": first["release"],
        "total_genes": len(symbols), "total_elite": len(elite),
        "captured_unique_gene_rows": len(observed), "complete_elite_set": True,
        "elite_symbols": sorted(elite),
        "negative_flag_rule": "Complete Elite set matched page summary; remaining full-CSV members are non-Elite",
    }
