"""Search actions against a frozen PubMed title and abstract index."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


STRATEGIES = ("keywords", "semantic", "hybrid", "related")
LEXICAL_COVERAGE = 3
WORD = re.compile(r"[A-Za-z0-9]+")
HAN = re.compile(r"[\u3400-\u9fff]")
STOP_WORDS = frozenset("a an and are as at be by does for from how in is of on or the to what when where".split())


@dataclass(frozen=True)
class Article:
    pmid: str
    title: str
    abstract: str

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.abstract}".strip()


def load_articles(path: Path) -> list[Article]:
    with path.open(encoding="utf-8-sig") as stream:
        articles = [Article(**json.loads(line)) for line in stream if line.strip()]
    if not articles or len({article.pmid for article in articles}) != len(articles):
        raise ValueError("The corpus must contain unique PubMed articles")
    return articles


def keywords(text: str) -> set[str]:
    return {word for word in WORD.findall(text.lower()) if len(word) > 1 and word not in STOP_WORDS}


class LiteratureIndex:
    def __init__(self, articles: list[Article], embeddings: np.ndarray) -> None:
        if len(embeddings) != len(articles):
            raise ValueError("Each article needs one normalized embedding")
        self.pmids = tuple(article.pmid for article in articles)
        self.embeddings = embeddings
        self.postings: dict[str, list[tuple[int, int]]] = {}
        lengths = []
        for index, article in enumerate(articles):
            counts = Counter(WORD.findall(f"{article.title} {article.title} {article.abstract}".lower()))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings.setdefault(term, []).append((index, count))
        lengths = np.asarray(lengths, dtype=np.float32)
        self.length_penalty = 1.2 * (0.25 + 0.75 * lengths / max(float(lengths.mean()), 1.0))
        self.idf = {term: float(np.log1p((len(articles) - len(rows) + 0.5) / (len(rows) + 0.5)))
                    for term, rows in self.postings.items()}

    def lexical_scores(self, terms: set[str]) -> np.ndarray:
        scores = np.zeros(len(self.pmids), dtype=np.float32)
        for term in sorted(terms & self.postings.keys()):
            indices, counts = np.asarray(self.postings[term], dtype=np.int32).T
            scores[indices] += self.idf[term] * 2.2 * counts / (counts + self.length_penalty[indices])
        return scores


def _ranking(scores: np.ndarray, eligible: np.ndarray | None = None) -> tuple[int, ...]:
    order = np.argsort(-scores, kind="stable")
    if eligible is not None:
        order = order[eligible[order]]
    return tuple(int(index) for index in order)


@dataclass(frozen=True)
class SearchState:
    tried: tuple[int, ...] = ()
    seen: tuple[int, ...] = ()


class LiteratureSearch:
    """One question's observable search state. Evaluation references are kept elsewhere."""

    def __init__(self, index: LiteratureIndex, question: str, embedding: np.ndarray, top_k: int) -> None:
        self.index = index
        self.embedding = embedding
        self.top_k = top_k
        terms = keywords(question)
        self.semantic = index.embeddings @ embedding
        lexical_scores = index.lexical_scores(terms)
        lexical = _ranking(lexical_scores, lexical_scores > 0)
        semantic = _ranking(self.semantic)
        fusion = np.zeros(len(index.pmids), dtype=np.float32)
        for ranked in (lexical, semantic):
            fusion[list(ranked)] += 1.0 / (60 + np.arange(1, len(ranked) + 1))
        self.rankings = (lexical, semantic, _ranking(fusion))
        matched_idfs = [index.idf[term] for term in sorted(terms & index.idf.keys())]
        self.question_features = (
            len(question) / 160,
            len(HAN.findall(question)) / max(len(question), 1),
            len(terms) / 20,
            len(matched_idfs) / max(len(terms), 1),
            sum(word.isupper() for word in WORD.findall(question)) / 5,
            sum(character.isdigit() for character in question) / max(len(question), 1),
            max(matched_idfs, default=0.0) / 8,
            sum(matched_idfs) / max(len(matched_idfs), 1) / 8,
        )

    def options(self, state: SearchState) -> tuple[int, ...]:
        count = len(STRATEGIES) if state.seen else len(STRATEGIES) - 1
        return tuple(action for action in range(count) if action not in state.tried)

    def advance(self, state: SearchState, action: int) -> SearchState:
        if action not in self.options(state):
            raise ValueError("Search action is unavailable in this state")
        if action == len(STRATEGIES) - 1:
            available = sorted(state.seen, key=lambda doc: -self.semantic[doc])[:2]
            context = self.index.embeddings[available].mean(axis=0)
            ranked = _ranking(self.semantic + 0.5 * (self.index.embeddings @ context))
        else:
            ranked = self.rankings[action]
        seen = set(state.seen)
        hits = tuple(index for index in ranked if index not in seen)[:self.top_k]
        return SearchState(state.tried + (action,), state.seen + hits)

    def features(self, state: SearchState, actions: tuple[int, ...]) -> np.ndarray:
        seen = self.semantic[list(state.seen)]
        context = (*self.question_features, len(state.seen) / self.top_k,
                   float(seen.max()) if seen.size else 0.0, float(seen.mean()) if seen.size else 0.0,
                   *(float(action in state.tried) for action in range(len(STRATEGIES))))
        return np.asarray([
            (*context, *(float(action == index) for index in range(len(STRATEGIES))))
            for action in actions
        ], dtype=np.float32)
