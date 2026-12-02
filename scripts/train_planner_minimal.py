"""Train a next-action baseline from planner-minimal-v1 exports."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier


def label(action):
    if action == "stop":
        return "control:stop"
    source = action.get("source_id")
    if source is None and action["capability_id"].startswith("graph."):
        source = "primekg"
    return action["capability_id"] + "|" + str(source or "")


def clean_question(text):
    names = {"primekg": "biomedical graph", "pubmed": "literature", "ctd": "chemical association records",
             "hgnc": "gene nomenclature", "ncbi gene": "species aware gene records", "fda": "regulatory records"}
    for name, replacement in names.items():
        text = re.sub(r"\b" + re.escape(name) + r"\b", replacement, text, flags=re.I)
    return text


def load(paths):
    rows = {split: [] for split in ("train", "validation", "test")}
    seen = set()
    skipped = Counter()
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                sample = json.loads(line)
                if sample.get("schema_version") != "planner-minimal-v1":
                    raise ValueError("Expected planner-minimal-v1: " + str(path))
                if sample["sample_id"] in seen:
                    skipped["duplicate_sample"] += 1
                    continue
                seen.add(sample["sample_id"])
                split = sample["split"]
                actions = {step["step_id"]: step for step in sample["reference_plan"]}
                observations = {step["step_id"]: step for step in sample["observations"]}
                for transition in sample["transitions"]:
                    target_id = transition["target_step_id"]
                    target = label(actions[target_id] if target_id != "stop" else "stop")
                    if target.endswith("|"):
                        skipped["missing_target_source"] += 1
                        continue
                    history = transition["history_step_ids"]
                    prior = [observations[sid] for sid in history[-3:] if sid in observations]
                    text = " ".join(json.dumps(item.get("observation", {}), ensure_ascii=False)[:300] for item in prior)
                    ordered_history = [(label(actions[sid]),
                                        json.dumps(observations[sid].get("observation", {}), ensure_ascii=False)[:300])
                                       for sid in history[-6:] if sid in actions and sid in observations]
                    ready = {label(actions[sid] if sid != "stop" else "stop") for sid in transition["acceptable_step_ids"]}
                    rows[split].append({"group": sample["split_group_id"], "sample": sample["sample_id"],
                                        "cohort": path.parent.name, "question": clean_question(sample["question"]),
                                        "target_step_id": target_id, "history_step_ids": list(history),
                                        "history": [label(actions[sid]) for sid in history if sid in actions],
                                        "observed_text": text, "ordered_history": ordered_history,
                                        "target": target, "ready": ready})
    groups = [{row["group"] for row in items} for items in rows.values()]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Split groups overlap")
    return rows, dict(skipped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    rows, skipped = load(args.datasets)
    labels = sorted({row["target"] for row in rows["train"]})
    label_index = {value: index for index, value in enumerate(labels)}
    vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
    vectorizer.fit([row["question"] + " " + row["observed_text"] for row in rows["train"]])

    def features(items):
        text = vectorizer.transform([row["question"] + " " + row["observed_text"] for row in items])
        history = np.zeros((len(items), len(labels)), dtype=np.float32)
        for index, row in enumerate(items):
            for previous in row["history"]:
                if previous in label_index:
                    history[index, label_index[previous]] += 1
            if history[index].sum():
                history[index] /= history[index].sum()
        return hstack((text, csr_matrix(history)), format="csr")

    train, validation, test = (rows[name] for name in ("train", "validation", "test"))
    x_train, x_validation, x_test = (features(items) for items in (train, validation, test))
    y_train = [label_index[row["target"]] for row in train]
    baseline = labels[Counter(y_train).most_common(1)[0][0]]
    models = {
        "logistic": LogisticRegression(max_iter=300, random_state=42),
        "mlp": MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=80, early_stopping=True,
                             n_iter_no_change=4, random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        def evaluate(items, x):
            predicted = [labels[index] for index in model.predict(x)]
            result = {"states": len(items), "exact": round(accuracy_score([row["target"] for row in items], predicted), 4),
                    "ready": round(sum(pred in row["ready"] for pred, row in zip(predicted, items)) / len(items), 4),
                    "source": round(sum(pred.rsplit("|", 1)[-1] == row["target"].rsplit("|", 1)[-1]
                                        for pred, row in zip(predicted, items)) / len(items), 4)}
            for name, keep in (("non_pubmed", lambda row: not row["target"].endswith("|pubmed")),
                               ("first", lambda row: not row["history"]),
                               ("new_cohort", lambda row: row["cohort"] == "dataset (1)")):
                chosen = [(pred, row) for pred, row in zip(predicted, items) if keep(row)]
                result[name] = {"states": len(chosen), "exact": round(sum(pred == row["target"] for pred, row in chosen) / len(chosen), 4) if chosen else None,
                                "ready": round(sum(pred in row["ready"] for pred, row in chosen) / len(chosen), 4) if chosen else None}
            return result
        results[name] = {"validation": evaluate(validation, x_validation), "test": evaluate(test, x_test)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = max(models, key=lambda name: results[name]["validation"]["ready"])
    joblib.dump({"model": models[selected], "vectorizer": vectorizer, "labels": labels}, args.output_dir / "selector.joblib")
    report = {"datasets": [{"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in args.datasets],
              "samples": {name: len({row["sample"] for row in items}) for name, items in rows.items()},
              "groups": {name: len({row["group"] for row in items}) for name, items in rows.items()},
              "states": {name: len(items) for name, items in rows.items()}, "classes": len(labels), "skipped": skipped,
              "selected_model": selected,
              "majority_label": baseline, "majority_test_exact": round(sum(row["target"] == baseline for row in test) / len(test), 4),
              "results": results, "limitations": "Action class only; no query arguments or live environment evaluation."}
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
