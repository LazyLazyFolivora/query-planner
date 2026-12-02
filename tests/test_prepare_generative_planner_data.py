"""Behavioral checks for supervised next-step export."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_generative_planner_data import convert  # noqa: E402


def _row(split="train"):
    return {
        "schema_version": "planner-minimal-v1", "sample_id": "s1", "split_group_id": "g1",
        "split": split, "question": "What is linked to CD19?",
        "catalog_views": {"all": [{"source_id": "pubmed", "enabled": True, "configured": True,
                                   "capabilities": [{"capability_id": "external.documents.search",
                                                     "arguments": {"query": "search words"}},
                                                    {"capability_id": "external.documents.read",
                                                     "arguments": {"id": "PMID"}}]}]},
        "reference_plan": [
            {"step_id": "a", "source_id": "pubmed", "capability_id": "external.documents.search",
             "semantic_args": {"query": "CD19 resistance"}},
            {"step_id": "b", "source_id": "pubmed", "capability_id": "external.documents.read",
             "semantic_args": {"id": "12345"}},
        ],
        "observations": [
            {"step_id": "a", "action": {"source_id": "pubmed", "capability_id": "external.documents.search",
                                         "semantic_args": {"query": "CD19 resistance"}}, "status": "succeeded",
             "observation": {"records": [{"id": "12345", "title": "Relevant article"}]}},
            {"step_id": "b", "action": {"source_id": "pubmed", "capability_id": "external.documents.read",
                                         "semantic_args": {"id": "12345"}}, "status": "succeeded",
             "observation": {"abstract": "Future answer, visible only after step b."}},
        ],
        "transitions": [
            {"history_step_ids": [], "target_step_id": "a", "acceptable_step_ids": ["a"]},
            {"history_step_ids": ["a"], "target_step_id": "b", "acceptable_step_ids": ["b"]},
            {"history_step_ids": ["a", "b"], "target_step_id": "stop", "acceptable_step_ids": ["stop"]},
        ],
    }


def test_targets_preserve_arguments_without_future_observations(tmpdir):
    tmp_path = Path(str(tmpdir))
    source = tmp_path / "dataset.jsonl"
    source.write_text(json.dumps(_row()), encoding="utf-8")
    report = convert([source], tmp_path / "out")
    rows = [json.loads(line) for line in (tmp_path / "out/train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert report["counts"]["train_steps"] == 3
    assert rows[0]["input"]["history"] == []
    assert rows[1]["target"] == {"decision": "act", "source_id": "pubmed",
                                  "capability_id": "external.documents.read", "semantic_args": {"id": "12345"}}
    assert "Future answer" not in json.dumps(rows[0]["input"])
    assert "Future answer" not in json.dumps(rows[1]["input"])
    assert "Future answer" in json.dumps(rows[2]["input"])
    assert rows[2]["target"] == {"decision": "stop"}


def test_same_group_cannot_cross_splits(tmpdir):
    tmp_path = Path(str(tmpdir))
    source = tmp_path / "dataset.jsonl"
    first, second = _row(), _row("test")
    second["sample_id"] = "s2"
    source.write_text("\n".join(map(json.dumps, (first, second))), encoding="utf-8")
    with pytest.raises(ValueError, match="Split leakage"):
        convert([source], tmp_path / "out")


def test_reference_argument_is_resolved_from_visible_prior_result(tmpdir):
    tmp_path = Path(str(tmpdir))
    row = _row()
    row["reference_plan"][1]["semantic_args"] = {
        "id": {"from_step": "a", "path": ["records", 0, "id"]}}
    source = tmp_path / "dataset.jsonl"
    source.write_text(json.dumps(row), encoding="utf-8")
    convert([source], tmp_path / "out")
    rows = [json.loads(line) for line in (tmp_path / "out/train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[1]["target"]["semantic_args"] == {"id": "12345"}
    assert rows[1]["input"]["history"][0]["observation"]["records"][0]["id"] == "12345"
