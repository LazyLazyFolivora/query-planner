"""Cache and replay live PubMed search, abstract and public full-text responses."""

from __future__ import annotations

import gzip
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4
from xml.etree import ElementTree as ET


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def atomic_write(path: Path, content: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def normalize(text: str) -> str:
    return " ".join(text.split())


def _node_text(node: ET.Element | None) -> str:
    return normalize("".join(node.itertext())) if node is not None else ""


@dataclass(frozen=True)
class Document:
    pmid: str
    title: str
    text: str
    pmcid: str = ""
    kind: str = "abstract"

    @property
    def key(self) -> str:
        return f"{self.pmid}:{self.kind}"

    @property
    def evidence(self) -> str:
        return normalize(f"{self.title} {self.text}")


def parse_abstracts(root: ET.Element) -> dict[str, Document]:
    documents = {}
    for article in root.findall("PubmedArticle"):
        citation = article.find("MedlineCitation")
        if citation is None:
            continue
        pmid = citation.findtext("PMID") or ""
        title = _node_text(citation.find("Article/ArticleTitle"))
        abstract = " ".join(_node_text(node) for node in citation.findall("Article/Abstract/AbstractText"))
        pmcid = article.findtext("PubmedData/ArticleIdList/ArticleId[@IdType='pmc']") or ""
        if pmid and title:
            documents[pmid] = Document(pmid, title, abstract[:1700], pmcid)
    return documents


def fulltext_excerpt(root: ET.Element, question: str) -> str:
    body = root.find("body") if root.tag == "article" else root.find(".//article/body")
    if body is None:
        return ""
    terms = set(re.findall(r"[A-Za-z0-9]{3,}", question.lower()))
    paragraphs = [_node_text(node) for node in body.iter("p")]
    paragraphs = [paragraph for paragraph in paragraphs if paragraph]
    ranked = sorted(
        enumerate(paragraphs), key=lambda item: -len(terms & set(re.findall(r"[a-z0-9]{3,}", item[1].lower()))),
    )
    selected = sorted(ranked[:12])
    return " […] ".join(paragraph for _, paragraph in selected)[:5100]


class PubMedLive:
    def __init__(self, cache: Path) -> None:
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.rate_lock = Lock()
        self.last_request = 0.0

    def _request(self, url: str, expected: set[str]) -> ET.Element:
        path = self.cache / (hashlib.sha256(url.encode()).hexdigest() + ".xml.gz")
        if path.is_file():
            return ET.fromstring(gzip.decompress(path.read_bytes()))
        attempts = 3
        for attempt in range(attempts):
            try:
                with self.rate_lock:
                    time.sleep(max(self.last_request + 0.4 - time.monotonic(), 0.0))
                    self.last_request = time.monotonic()
                request = Request(url, headers={"User-Agent": "query-planner-live-evaluation/1.0"})
                with urlopen(request, timeout=25) as response:
                    payload = response.read()
                root = ET.fromstring(payload)
                if root.tag not in expected or root.find("./ERROR") is not None:
                    raise ValueError(f"Unexpected literature response: {root.tag}")
                atomic_write(path, gzip.compress(payload))
                return root
            except (OSError, ValueError, ET.ParseError) as exc:
                if isinstance(exc, HTTPError) and exc.code in {400, 403, 404, 410}:
                    raise
                if attempt + 1 == attempts:
                    if isinstance(exc, ET.ParseError):
                        raise ValueError("Invalid literature XML response") from exc
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError("Unreachable")

    def search(self, query: str, limit: int) -> tuple[str, ...]:
        params = urlencode({"db": "pubmed", "term": query, "retmax": limit, "sort": "relevance", "retmode": "xml"})
        root = self._request(f"{EUTILS}esearch.fcgi?{params}", {"eSearchResult"})
        return tuple(dict.fromkeys(node.text for node in root.findall("IdList/Id") if node.text))

    def abstracts(self, pmids: tuple[str, ...]) -> dict[str, Document]:
        if not pmids:
            return {}
        params = urlencode({"db": "pubmed", "id": ",".join(sorted(set(pmids))), "retmode": "xml"})
        return parse_abstracts(self._request(f"{EUTILS}efetch.fcgi?{params}", {"PubmedArticleSet"}))

    def fulltext(self, abstract: Document, question: str) -> Document | None:
        if not re.fullmatch(r"PMC\d+", abstract.pmcid):
            return None
        params = urlencode({"db": "pmc", "id": abstract.pmcid.removeprefix("PMC"), "retmode": "xml"})
        root = self._request(f"{EUTILS}efetch.fcgi?{params}", {"article", "articles", "pmc-articleset"})
        text = fulltext_excerpt(root, question)
        if not text:
            return None
        return Document(abstract.pmid, abstract.title, text, abstract.pmcid, "fulltext")
