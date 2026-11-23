"""Load objective questions and split connected entity and source groups."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ObjectiveQuestion:
    question_id: str
    question: str
    entity_id: str
    difficulty: str
    references: tuple[tuple[str, str], ...]
    generation_trace: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    @property
    def pmids(self) -> frozenset[str]:
        return frozenset(
            record_id.removeprefix("pmid:")
            for provider, record_id in self.references
            if provider == "pubmed" and record_id.removeprefix("pmid:").isdigit()
        )


def _restore_shared_trace(row: dict[str, Any], steps_by_run: dict[str, list[dict[str, Any]]]) -> None:
    trace = row.get("generation_trace")
    if not isinstance(trace, dict) or trace.get("schema_version") != "objective-generation-trace-v3":
        return

    run_id = row.get("run_id")
    shared = trace["shared_step_count"]
    suffix = trace["steps"]
    if not isinstance(run_id, str) or not run_id or type(shared) is not int or not isinstance(suffix, list):
        raise ValueError("Invalid run ID, shared step count, or step list")
    history = steps_by_run.setdefault(run_id, [])
    if not 0 <= shared <= len(history) or (suffix and shared != len(history)):
        raise ValueError("The shared steps must have appeared earlier in the same dataset")
    last_sequence = history[-1]["sequence"] if history else -1
    for step in suffix:
        sequence = step["sequence"]
        if type(sequence) is not int or sequence <= last_sequence:
            raise ValueError("New steps must be in strictly increasing sequence order")
        last_sequence = sequence
    history.extend(suffix)
    trace["steps"] = deepcopy(history[:shared + len(suffix)])
    trace["schema_version"] = "objective-generation-trace-v2"
    del trace["shared_step_count"]


def _dataset_rows(path: Path, *, restore_traces: bool) -> Iterator[tuple[int, dict[str, Any]]]:
    steps_by_run: dict[str, list[dict[str, Any]]] = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected one question object")
            except ValueError as exc:
                raise ValueError(f"Invalid objective question on line {line_no}") from exc
            if restore_traces:
                try:
                    _restore_shared_trace(row, steps_by_run)
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid generation trace on line {line_no}: {exc}") from exc
            yield line_no, row


def iter_objective_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Read complete question records, restoring shared steps in file order."""
    for _, row in _dataset_rows(path, restore_traces=True):
        yield row


def load_objective_questions(path: Path, *, include_generation_trace: bool = False) -> list[ObjectiveQuestion]:
    questions = []
    ids: set[str] = set()
    for line_no, row in _dataset_rows(path, restore_traces=include_generation_trace):
        try:
            question = ObjectiveQuestion(
                row["question_id"].strip(), row["question"].strip(), row["entity_id"].strip(),
                row.get("assessed_difficulty") or "unknown",
                tuple(sorted({
                    (source["provider_id"].strip().lower(), source["source_record_id"].strip().lower())
                    for source in row["answer_sources"]
                })),
                generation_trace=row.get("generation_trace") if include_generation_trace else None,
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
