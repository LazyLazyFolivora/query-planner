"""Convert planner-minimal-v1 trajectories into next-action generation examples.

Each input contains the question, the tool catalog, and observations from completed
steps only. Each target is one executable action (including arguments) or stop.

Example:
    python scripts/prepare_generative_planner_data.py data/dataset/dataset.jsonl \
      "data/dataset (1)/dataset.jsonl" --output-dir outputs/generative-planner-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SPLITS = ("train", "validation", "test")


def compact(value: Any, *, max_items: int, max_string: int, depth: int = 0) -> Any:
    """Bound tool results while keeping their structure and leading record IDs."""
    if isinstance(value, str):
        return value[:max_string]
    if isinstance(value, list):
        return [compact(item, max_items=max_items, max_string=max_string, depth=depth + 1)
                for item in value[:max_items]]
    if isinstance(value, dict):
        if {"head", "tail", "relation"} <= value.keys():
            def entity_ref(entity: Any) -> Any:
                return entity.get("entity_ref", entity.get("name")) if isinstance(entity, dict) else entity
            return {"head": entity_ref(value["head"]), "tail": entity_ref(value["tail"]),
                    "relation": value["relation"], "record_id": value.get("record_id")}
        if depth >= 5:
            return {key: value[key] for key in ("id", "record_id", "entity_ref", "name")
                    if key in value and isinstance(value[key], (str, int))}
        return {key: compact(item, max_items=max_items, max_string=max_string, depth=depth + 1)
                for key, item in value.items() if key not in {"raw_response", "raw_html"}}
    return value


def tool_catalog(row: dict[str, Any]) -> list[dict[str, Any]]:
    views = row.get("catalog_views", {})
    sources = views.get("all", []) if isinstance(views, dict) else []
    catalog: dict[tuple[str, str], dict[str, Any]] = {}
    for source in sources:
        if not isinstance(source, dict) or not source.get("enabled", True) or not source.get("configured", True):
            continue
        source_id = source.get("source_id")
        for capability in source.get("capabilities", []):
            if isinstance(source_id, str) and isinstance(capability, dict):
                capability_id = capability.get("capability_id")
                if isinstance(capability_id, str):
                    catalog[(source_id, capability_id)] = {
                        "source_id": source_id,
                        "capability_id": capability_id,
                        "arguments": sorted(capability.get("arguments", {})),
                    }
    return [catalog[key] for key in sorted(catalog)]


def resolve_args(value: Any, observations: dict[str, dict[str, Any]], history_ids: set[str]) -> Any:
    """Materialize trajectory references using observations available before the target."""
    if isinstance(value, dict):
        if set(value) == {"from_step", "path"}:
            step_id, path = value["from_step"], value["path"]
            if step_id not in history_ids or step_id not in observations or not isinstance(path, list):
                raise ValueError(f"Reference is unavailable before the action: {step_id}")
            result: Any = observations[step_id].get("observation", {})
            try:
                for part in path:
                    result = result[part]
            except (IndexError, KeyError, TypeError) as exc:
                raise ValueError(f"Reference path is invalid: {step_id} {path}") from exc
            return result
        return {key: resolve_args(item, observations, history_ids) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_args(item, observations, history_ids) for item in value]
    return value


def make_example(row: dict[str, Any], transition: dict[str, Any], *, max_history: int,
                 max_items: int, max_string: int) -> dict[str, Any] | None:
    plan = {step["step_id"]: step for step in row["reference_plan"]}
    observations = {step["step_id"]: step for step in row["observations"]}
    history_ids = transition["history_step_ids"]
    target_id = transition["target_step_id"]
    if any(step_id not in plan or step_id not in observations for step_id in history_ids):
        raise ValueError(f"Missing historical step in {row['sample_id']}")
    if target_id != "stop" and target_id not in plan:
        raise ValueError(f"Missing target step in {row['sample_id']}: {target_id}")

    catalog = tool_catalog(row)
    allowed = {(item["source_id"], item["capability_id"]) for item in catalog}
    if target_id == "stop":
        target: dict[str, Any] = {"decision": "stop"}
    else:
        step = plan[target_id]
        source_id = step.get("source_id")
        capability_id = step["capability_id"]
        # A missing source ID makes the action impossible to dispatch unambiguously.
        if not isinstance(source_id, str) or (source_id, capability_id) not in allowed:
            return None
        args = step.get("semantic_args")
        if not isinstance(args, dict):
            return None
        args = resolve_args(args, observations, set(history_ids))
        target = {"decision": "act", "source_id": source_id,
                  "capability_id": capability_id, "semantic_args": args}

    history = []
    for step_id in history_ids[-max_history:] if max_history else []:
        observed = observations[step_id]
        history.append({
            "step_id": step_id,
            "action": {key: observed["action"].get(key) for key in
                       ("source_id", "capability_id", "semantic_args")},
            "status": observed.get("status"),
            "observation": compact(observed.get("observation", {}),
                                   max_items=max_items, max_string=max_string),
        })
    tools_by_source: dict[str, list[str]] = {}
    for item in catalog:
        tools_by_source.setdefault(item["source_id"], []).append(item["capability_id"])
    prompt = {"question": row["question"], "available_tools": tools_by_source, "history": history}
    return {
        "schema_version": "generative-planner-step-v1",
        "sample_id": row["sample_id"],
        "split_group_id": row["split_group_id"],
        "split": row["split"],
        "step_index": len(history_ids),
        "omitted_history_steps": max(0, len(history_ids) - max_history),
        "input": prompt,
        "target": target,
    }


def convert(paths: list[Path], output_dir: Path, *, max_history: int = 32,
            max_items: int = 12, max_string: int = 180) -> dict[str, Any]:
    if max_history < 0 or max_items < 1 or max_string < 1:
        raise ValueError("max_history must be nonnegative; max_items and max_string must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    input_lengths: list[int] = []
    split_by_group: dict[str, str] = {}
    seen_samples: dict[str, tuple[str, str]] = {}
    outputs = {name: (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") for name in SPLITS}
    try:
        for path in paths:
            with path.open(encoding="utf-8-sig") as stream:
                for line_no, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("schema_version") != "planner-minimal-v1":
                        raise ValueError(f"Unsupported schema at {path}:{line_no}")
                    sample_id, group, split = (row[key] for key in ("sample_id", "split_group_id", "split"))
                    if split not in outputs:
                        raise ValueError(f"Invalid split at {path}:{line_no}: {split}")
                    if sample_id in seen_samples:
                        if seen_samples[sample_id] != (group, split):
                            raise ValueError(f"Conflicting duplicate sample: {sample_id}")
                        counts["duplicate_samples"] += 1
                        continue
                    previous = split_by_group.setdefault(group, split)
                    if previous != split:
                        raise ValueError(f"Split leakage: group {group} occurs in {previous} and {split}")
                    seen_samples[sample_id] = (group, split)
                    counts[f"{split}_samples"] += 1
                    for transition in row["transitions"]:
                        example = make_example(row, transition, max_history=max_history,
                                               max_items=max_items, max_string=max_string)
                        if example is None:
                            counts["skipped_unavailable_or_ambiguous_action"] += 1
                            continue
                        outputs[split].write(json.dumps(example, ensure_ascii=False, separators=(",", ":")) + "\n")
                        input_lengths.append(len(json.dumps(example["input"], ensure_ascii=False)))
                        counts[f"{split}_steps"] += 1
                        counts[f"target_{example['target']['decision']}"] += 1
    finally:
        for stream in outputs.values():
            stream.close()
    report = {
        "schema_version": "generative-planner-export-v1",
        "sources": [{"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for path in paths],
        "settings": {"max_history": max_history, "max_items": max_items, "max_string": max_string},
        "counts": dict(sorted(counts.items())),
        "input_characters": {"median": sorted(input_lengths)[len(input_lengths) // 2],
                             "p95": sorted(input_lengths)[int(0.95 * (len(input_lengths) - 1))],
                             "max": max(input_lengths)},
        "note": "Inputs contain the public question, available source/action IDs, and earlier tool observations. Targets have resolved executable arguments, but reference actions are not proven optimal. Truncated history or result lists may omit information needed to derive an argument.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-history", type=int, default=32)
    parser.add_argument("--max-items", type=int, default=12)
    parser.add_argument("--max-string", type=int, default=180)
    args = parser.parse_args()
    report = convert(args.datasets, args.output_dir, max_history=args.max_history,
                     max_items=args.max_items, max_string=args.max_string)
    print(json.dumps(report["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
