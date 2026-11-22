"""Load objective questions and split connected entity and source groups."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ObjectiveQuestion:
    question_id: str
    question: str
    entity_id: str
    difficulty: str
    references: tuple[tuple[str, str], ...]

    @property
    def pmids(self) -> frozenset[str]:
        return frozenset(
            record_id.removeprefix("pmid:")
            for provider, record_id in self.references
            if provider == "pubmed" and record_id.removeprefix("pmid:").isdigit()
        )


def load_objective_questions(path: Path) -> list[ObjectiveQuestion]:
    questions = []
    ids: set[str] = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                question = ObjectiveQuestion(
                    row["question_id"].strip(), row["question"].strip(), row["entity_id"].strip(),
                    row.get("assessed_difficulty") or "unknown",
                    tuple(sorted({
                        (source["provider_id"].strip().lower(), source["source_record_id"].strip().lower())
                        for source in row["answer_sources"]
                    })),
                )
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"Invalid objective question on line {line_no}") from exc
            if not all((question.question_id, question.question, question.entity_id)):
                raise ValueError(f"Empty question ID, question, or entity ID on line {line_no}")
            if question.question_id in ids:
                raise ValueError(f"Duplicate question ID on line {line_no}")
            ids.add(question.question_id)
            questions.append(question)
    return questions


def grouped_splits(questions: list[ObjectiveQuestion], seed: int) -> dict[str, list[ObjectiveQuestion]]:
    """Keep shared entities, citations, and exact question duplicates together."""
    parents = list(range(len(questions)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    first_seen: dict[tuple[str, ...], int] = {}
    for index, question in enumerate(questions):
        keys = [
            ("entity", question.entity_id.casefold()),
            ("question", " ".join(question.question.casefold().split())),
            *(("reference", provider, source) for provider, source in question.references if provider and source),
        ]
        for key in keys:
            current_root = root(index)
            other_root = root(first_seen.setdefault(key, index))
            parents[max(current_root, other_root)] = min(current_root, other_root)

    components: dict[int, list[ObjectiveQuestion]] = {}
    for index, question in enumerate(questions):
        components.setdefault(root(index), []).append(question)

    groups = sorted(components.values(), key=lambda group: min(q.question_id for q in group))
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    fractions = {"train": 0.7, "validation": 0.15, "test": 0.15}
    splits: dict[str, list[ObjectiveQuestion]] = {name: [] for name in fractions}
    for group in groups:
        split = min(splits, key=lambda name: (len(splits[name]) + len(group)) / fractions[name])
        splits[split].extend(group)
    return {name: sorted(rows, key=lambda question: question.question_id) for name, rows in splits.items()}
