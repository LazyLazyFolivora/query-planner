"""Build a leakage-separated review packet for next-source decisions."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import joblib

from compare_ordered_state import fit_variant
from diagnose_planner_minimal import features, source
from train_planner_minimal import clean_question, label, load


def compact_observation(value, limit=1200):
    """Keep a bounded review excerpt; the original export remains authoritative."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return encoded[:limit]


def file_sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def select(rows, size, seed):
    by_group = defaultdict(list)
    for row in rows:
        if (row["history"] and source(row["history"][-1])
                and source(row["target"]) not in {"", "stop"}
                and source(row["history"][-1]) != source(row["target"])):
            by_group[row["group"]].append(row)
    groups = sorted(by_group)
    random.Random(seed).shuffle(groups)
    # Alternate cohorts so the packet is not dominated by the older export.
    cohorts = defaultdict(list)
    for group in groups:
        cohorts[by_group[group][0]["cohort"]].append(group)
    chosen = []
    while len(chosen) < size and any(cohorts.values()):
        for cohort in sorted(cohorts):
            if cohorts[cohort] and len(chosen) < size:
                group = cohorts[cohort].pop()
                chosen.append(by_group[group][0])
    return chosen, len(by_group)


def original_samples(paths, sample_ids):
    found = {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                item = json.loads(line)
                if item["sample_id"] in sample_ids and item["sample_id"] not in found:
                    found[item["sample_id"]] = item
    return found


def make_records(row, sample, predicted):
    actions = {step["step_id"]: step for step in sample["reference_plan"]}
    observations = {step["step_id"]: step for step in sample["observations"]}
    transition = next(item for item in sample["transitions"]
                      if item["target_step_id"] == row["target_step_id"]
                      and item["history_step_ids"] == row["history_step_ids"])
    visible = {
        "sample_id": row["sample"], "group_id": row["group"], "cohort": row["cohort"],
        "question": clean_question(sample["question"]),
        "available_actions": [
            {"source_id": entry["source_id"], "capability_id": capability["capability_id"],
             "information_types": capability.get("information_types", [])}
            for entry in sample.get("catalog_views", {}).get("all", []) if entry.get("configured", False)
            for capability in entry.get("capabilities", [])
        ],
        "history": [{"step_id": sid, "action": observations[sid].get("action"),
                     "status": observations[sid].get("status"),
                     "observation_excerpt": compact_observation(observations[sid].get("observation", {}))}
                    for sid in row["history_step_ids"] if sid in observations],
        "previous_source": source(row["history"][-1]),
        "review": {"question_requirements": [], "covered_requirements": [],
                   "uncovered_requirements": [], "necessary_next_source": "unknown",
                   "alternative_valid_sources": [], "evidence_step_ids": [], "reason": ""},
    }
    target = actions[row["target_step_id"]]
    ready_actions = {label(actions[sid] if sid != "stop" else "stop")
                     for sid in transition["acceptable_step_ids"]}
    audit = {
        "sample_id": row["sample"], "group_id": row["group"],
        "target_step_id": row["target_step_id"], "reference_action": label(target),
        "reference_information_need": target.get("information_need"),
        "reference_semantic_args": target.get("semantic_args"),
        "model_prediction": predicted,
        "acceptable_actions": sorted(ready_actions),
        "candidate_assessments": [
            {"action": entry["capability_id"] + "|" + entry["source_id"],
             "status": "reference_ready" if entry["capability_id"] + "|" + entry["source_id"] in ready_actions
             else "unverified"}
            for entry in visible["available_actions"]
        ],
        "model_predicted_ready": predicted in row["ready"],
        "model_predicted_source_correct": source(predicted) == source(row["target"]),
    }
    return visible, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    if not 30 <= args.size <= 50:
        parser.error("pilot size must be between 30 and 50 independent groups")
    rows, skipped = load(args.datasets)
    selected, eligible_groups = select(rows[args.split], args.size, args.seed)
    if len(selected) < args.size:
        parser.error(f"only {len(selected)} eligible groups in {args.split}")
    samples = original_samples(args.datasets, {row["sample"] for row in selected})
    artifact = joblib.load(args.model)
    predictions = [artifact["labels"][index] for index in artifact["model"].predict(
        features(selected, artifact["vectorizer"], artifact["labels"]))]
    paired = [make_records(row, samples[row["sample"]], prediction)
              for row, prediction in zip(selected, predictions)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, position in (("visible-review.jsonl", 0), ("reference-audit.jsonl", 1)):
        (args.output_dir / filename).write_text(
            "".join(json.dumps(pair[position], ensure_ascii=False) + "\n" for pair in paired),
            encoding="utf-8")
    labels = sorted({row["target"] for row in rows["train"]})
    comparison = {
        variant: fit_variant(rows["train"], selected, selected, labels, variant)["validation"]["source_switch"]
        for variant in ("counts", "ordered_evidence")
    }
    report = {
        "split": args.split, "seed": args.seed, "independent_groups": len(selected),
        "inputs_sha256": {str(path): file_sha256(path) for path in [*args.datasets, args.model]},
        "eligible_groups": eligible_groups, "cohorts": dict(Counter(row["cohort"] for row in selected)),
        "source_switches": dict(Counter(source(row["history"][-1]) + " -> " + source(row["target"])
                                        for row in selected)),
        "reference_ready_hit": round(sum(pred in row["ready"] for row, pred in zip(selected, predictions)) / len(selected), 4),
        "reference_source_hit": round(sum(source(pred) == source(row["target"])
                                          for row, pred in zip(selected, predictions)) / len(selected), 4),
        "logistic_comparison": comparison,
        "skipped_during_load": skipped,
        "interpretation": "Reference-plan scores are diagnostic only. Review fields are blank; no semantic coverage or negative label has been inferred.",
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
