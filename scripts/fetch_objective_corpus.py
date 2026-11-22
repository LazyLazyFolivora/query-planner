#!/usr/bin/env python3
"""Freeze public PubMed titles and abstracts for the objective retrieval experiment."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.objective import load_objective_questions


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
BACKGROUND = (
    "Humans[MeSH Terms] AND gene expression[MeSH Terms]",
    "Humans[MeSH Terms] AND genetic variation[MeSH Terms]",
    "Humans[MeSH Terms] AND protein binding[MeSH Terms]",
    "Humans[MeSH Terms] AND molecular biology[MeSH Terms]",
)


def fetch(name: str, params: dict[str, str], cache: Path) -> bytes:
    url = EUTILS + name + ".fcgi?" + urlencode({"db": "pubmed", **params})
    path = cache / (hashlib.sha256(url.encode()).hexdigest() + ".xml.gz")
    if path.exists():
        return gzip.decompress(path.read_bytes())
    for attempt in range(4):
        try:
            time.sleep(0.4)
            request = Request(url, headers={"User-Agent": "query-planner-corpus/1.0"})
            with urlopen(request, timeout=30) as response:
                payload = response.read()
            root = ElementTree.fromstring(payload)
            if root.tag not in {"eSearchResult", "PubmedArticleSet"} or root.find(".//ERROR") is not None:
                raise ValueError(f"Unexpected response to PubMed {name}: {root.tag}")
            temp = path.with_suffix(".tmp")
            temp.write_bytes(gzip.compress(payload))
            temp.replace(path)
            return payload
        except (OSError, ValueError, ElementTree.ParseError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("Unreachable")


def articles(payload: bytes) -> list[dict[str, str]]:
    records = []
    for article in ElementTree.fromstring(payload).findall("PubmedArticle/MedlineCitation"):
        pmid = article.findtext("PMID", default="")
        title_node = article.find("Article/ArticleTitle")
        title = "" if title_node is None else "".join(title_node.itertext()).strip()
        abstract = "\n".join(
            "".join(part.itertext()).strip() for part in article.findall("Article/Abstract/AbstractText")
        ).strip()
        if pmid and title:
            records.append({"pmid": pmid, "title": title, "abstract": abstract})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--background-per-query", type=int, default=250)
    args = parser.parse_args()
    if args.background_per_query < 0:
        parser.error("--background-per-query must be nonnegative")

    cache = args.output.parent / "pubmed-cache"
    cache.mkdir(parents=True, exist_ok=True)
    gold = {pmid for question in load_objective_questions(args.dataset) for pmid in question.pmids}
    background: set[str] = set()
    if args.background_per_query:
        for term in BACKGROUND:
            payload = fetch("esearch", {
                "term": term, "retmax": str(args.background_per_query), "sort": "relevance",
            }, cache)
            background.update(node.text for node in ElementTree.fromstring(payload).findall("IdList/Id") if node.text)
    ids = sorted(gold | background, key=int)
    records: dict[str, dict[str, str]] = {}
    for offset in range(0, len(ids), 100):
        batch = ids[offset:offset + 100]
        payload = fetch("efetch", {"id": ",".join(batch), "retmode": "xml"}, cache)
        records.update((article["pmid"], article) for article in articles(payload))
        print(f"PubMed {offset + len(batch)}/{len(ids)} IDs processed, {len(records)} titles", flush=True)
    if not records:
        raise ValueError("No PubMed titles found")

    temp = args.output.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for pmid in sorted(records, key=int):
            stream.write(json.dumps(records[pmid], ensure_ascii=False) + "\n")
    temp.replace(args.output)
    print(f"Saved {len(records)} titles, {len(gold & records.keys())}/{len(gold)} cited PMIDs", flush=True)


if __name__ == "__main__":
    main()
