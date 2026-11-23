import json

import numpy as np
import pytest

from src.datasets.objective import ObjectiveQuestion, grouped_splits, iter_objective_rows, load_objective_questions
from src.execution.literature import Article, LiteratureIndex, LiteratureSearch, SearchState
from src.training.literature import collect_case, evaluate, fixed_route, preferences


def test_split_keeps_entity_and_source_components_together():
    shared = (("pubmed", "pmid:1"),)
    questions = [
        ObjectiveQuestion("1", "First question", "A", "easy", shared),
        ObjectiveQuestion("2", "Second question", "B", "easy", shared),
        ObjectiveQuestion("3", "Third question", "B", "easy", (("pubmed", "pmid:2"),)),
        *[ObjectiveQuestion(str(i), f"Question {i}", f"Entity {i}", "easy", ()) for i in range(4, 25)],
    ]

    splits = grouped_splits(questions, 42)
    membership = {q.question_id: split for split, rows in splits.items() for q in rows}
    assert len(membership) == len(questions)
    assert membership["1"] == membership["2"] == membership["3"]
    assert splits == grouped_splits(list(reversed(questions)), 42)


def test_loader_exposes_only_question_and_reference_identifiers(tmp_path):
    dataset = tmp_path / "export.jsonl"
    dataset.write_text(json.dumps({
        "question_id": "q1", "question": "What is the function?", "entity_id": "A",
        "answer": ["private answer"], "suggested_retrieval": {"query": "private query"},
        "answer_sources": [{"provider_id": "PubMed", "source_record_id": "PMID:12345"}],
    }), encoding="utf-8")

    [question] = load_objective_questions(dataset)
    assert question.question == "What is the function?"
    assert question.pmids == {"12345"}
    assert not hasattr(question, "answer")
    assert not hasattr(question, "suggested_retrieval")


def test_loader_restores_shared_traces_in_question_order(tmp_path):
    dataset = tmp_path / "export.jsonl"
    rows = []
    for index, (run_id, shared, sequences) in enumerate([
        ("run-a", 0, [4, 6]), ("run-b", 0, [4]), ("run-a", 1, []), ("run-a", 2, [9]),
    ]):
        rows.append({
            "question_id": f"q{index}", "question": f"Question {index}", "entity_id": run_id,
            "answer_sources": [], "run_id": run_id,
            "generation_trace": {
                "schema_version": "objective-generation-trace-v3", "shared_step_count": shared,
                "steps": [{"sequence": seq, "action": "retrieve_materials"} for seq in sequences],
            },
        })
    rows.append(dict(rows[0], question_id="legacy", generation_trace={
        "schema_version": "objective-generation-trace-v2", "steps": [{"sequence": 2}],
    }))
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    restored = list(iter_objective_rows(dataset))
    assert [row["question_id"] for row in restored] == [row["question_id"] for row in rows]
    traces = [row["generation_trace"] for row in restored]
    assert [[step["sequence"] for step in t["steps"]] for t in traces] == [[4, 6], [4], [4], [4, 6, 9], [2]]
    assert traces[-1] == rows[-1]["generation_trace"]
    assert [q.generation_trace for q in load_objective_questions(dataset, include_generation_trace=True)] == traces
    assert all(q.generation_trace is None for q in load_objective_questions(dataset))
    traces[0]["steps"][0]["sequence"] = 100
    assert traces[2]["steps"][0]["sequence"] == 4

    dataset.write_text(json.dumps(rows[2]), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid generation trace on line 1"):
        list(iter_objective_rows(dataset))


def test_search_comparisons_use_only_the_observed_state_as_features():
    index = LiteratureIndex([
        Article("1", "Specific protein", ""),
        Article("2", "Alternate article", ""),
        Article("3", "Follow-up", ""),
    ], np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]], dtype=np.float32))
    search = LiteratureSearch(index, "Specific protein", np.array([1.0, 0.0], dtype=np.float32), top_k=1)
    start = SearchState()
    assert search.options(start) == (0, 1, 2)
    first = search.advance(start, 1)
    assert first.seen == (1,)
    assert 3 in search.options(first)
    assert search.advance(first, 0).seen == (1, 0)

    case = collect_case("q1", search, frozenset({"1"}))
    other_labels = collect_case("q1", search, frozenset({"2"}))
    np.testing.assert_array_equal(case.branches[0].features, other_labels.branches[0].features)
    assert case.branches[0].hits != other_labels.branches[0].hits
    metrics, _ = evaluate([case], fixed_route(1, 0))
    assert metrics["first_round_recall"] == 0.0
    assert metrics["citation_recall"] == 1.0
    assert len(preferences([case])[0]) > 0
