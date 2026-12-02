"""Compare count-only and ordered-history state features on fixed planner splits."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from diagnose_planner_minimal import evaluate
from train_planner_minimal import load


def text_of(row, variant):
    if variant != "ordered_evidence":
        return row["question"] + " " + row["observed_text"]
    pieces = [row["question"]]
    for position, (action, observation) in enumerate(row["ordered_history"]):
        pieces.append(" step" + str(position + 1) + " " + action.replace("|", " ").replace(".", " ") + " " + observation)
    return " ".join(pieces)


def fit_variant(train, validation, test, labels, variant):
    index = {value: pos for pos, value in enumerate(labels)}
    vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
    vectorizer.fit([text_of(row, variant) for row in train])

    def features(rows):
        text = vectorizer.transform([text_of(row, variant) for row in rows])
        counts = np.zeros((len(rows), len(labels)), dtype=np.float32)
        positions = np.zeros((len(rows), 4 * len(labels)), dtype=np.float32)
        for row_index, row in enumerate(rows):
            for action in row["history"]:
                if action in index:
                    counts[row_index, index[action]] += 1
            if counts[row_index].sum():
                counts[row_index] /= counts[row_index].sum()
            if variant != "counts":
                for offset, action in enumerate(reversed(row["history"][-4:])):
                    if action in index:
                        positions[row_index, offset * len(labels) + index[action]] = 1
        fields = (text, csr_matrix(counts)) if variant == "counts" else (text, csr_matrix(counts), csr_matrix(positions))
        return hstack(fields, format="csr")

    model = LogisticRegression(max_iter=300, random_state=42)
    model.fit(features(train), [index[row["target"]] for row in train])

    def predict(rows):
        return [labels[value] for value in model.predict(features(rows))]

    validation_pred = predict(validation)
    return {"validation": evaluate(validation, validation_pred), "model": model,
            "vectorizer": vectorizer, "predict_test": lambda: evaluate(test, predict(test))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows, skipped = load(args.datasets)
    train, validation, test = (rows[name] for name in ("train", "validation", "test"))
    labels = sorted({row["target"] for row in train})
    variants = {}
    for variant in ("counts", "ordered_actions", "ordered_evidence"):
        variants[variant] = fit_variant(train, validation, test, labels, variant)
    baseline = variants["counts"]["validation"]["all"]["ready"]
    candidates = [name for name, value in variants.items()
                  if value["validation"]["all"]["ready"] >= baseline - 0.02]
    selected = max(candidates, key=lambda name: variants[name]["validation"]["source_switch"]["ready"])
    report = {"samples": {name: len({row["sample"] for row in items}) for name, items in rows.items()},
              "states": {name: len(items) for name, items in rows.items()}, "skipped": skipped,
              "selection_rule": "Highest validation source-switch ready among variants within 2 points of baseline overall ready",
              "selected": selected,
              "validation": {name: value["validation"] for name, value in variants.items()},
              "test": {name: variants[name]["predict_test"]() for name in {"counts", selected}},
              "limitations": "Ordered features are still shallow TF-IDF and last-four-action positions, not a recurrent neural model."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected, "validation": report["validation"], "test": report["test"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
