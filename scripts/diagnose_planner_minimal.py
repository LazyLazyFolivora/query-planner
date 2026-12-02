"""Audit a frozen test split and validation learning curves by independent question group."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from train_planner_minimal import load


def source(action):
    return "stop" if action == "control:stop" else action.rsplit("|", 1)[-1]


def features(rows, vectorizer, labels):
    text = vectorizer.transform([row["question"] + " " + row["observed_text"] for row in rows])
    counts = np.zeros((len(rows), len(labels)), dtype=np.float32)
    index = {label: position for position, label in enumerate(labels)}
    for position, row in enumerate(rows):
        for action in row["history"]:
            if action in index:
                counts[position, index[action]] += 1
        if counts[position].sum():
            counts[position] /= counts[position].sum()
    return hstack((text, csr_matrix(counts)), format="csr")


def evaluate(rows, predicted):
    def score(pairs):
        return {"states": len(pairs),
                "exact": round(sum(pred == row["target"] for row, pred in pairs) / len(pairs), 4) if pairs else None,
                "ready": round(sum(pred in row["ready"] for row, pred in pairs) / len(pairs), 4) if pairs else None,
                "source": round(sum(source(pred) == source(row["target"]) for row, pred in pairs) / len(pairs), 4) if pairs else None}
    pairs = list(zip(rows, predicted))
    segments = {
        "all": pairs,
        "new_cohort": [(row, pred) for row, pred in pairs if row["cohort"] == "dataset (1)"],
        "non_pubmed": [(row, pred) for row, pred in pairs if source(row["target"]) not in {"pubmed", "stop"}],
        "first": [(row, pred) for row, pred in pairs if not row["history"]],
        "source_switch": [(row, pred) for row, pred in pairs if row["history"] and
                          source(row["history"][-1]) != source(row["target"]) and source(row["target"]) != "stop"],
    }
    return {name: score(items) for name, items in segments.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows, skipped = load(args.datasets)
    train, validation, test = (rows[name] for name in ("train", "validation", "test"))
    artifact = joblib.load(args.model)
    labels = artifact["labels"]
    test_x = features(test, artifact["vectorizer"], labels)
    predicted = [labels[index] for index in artifact["model"].predict(test_x)]
    by_target = defaultdict(list)
    confusion = Counter()
    for row, pred in zip(test, predicted):
        by_target[row["target"]].append((row, pred))
        if pred != row["target"]:
            confusion[(row["target"], pred)] += 1
    test_audit = {"segments": evaluate(test, predicted),
                  "by_target": {target: evaluate([row for row, _ in pairs], [pred for _, pred in pairs])["all"]
                                for target, pairs in sorted(by_target.items())},
                  "top_confusions": [{"target": target, "predicted": pred, "states": n}
                                     for (target, pred), n in confusion.most_common(15)]}
    groups = defaultdict(list)
    for row in train:
        groups[row["group"]].append(row)
    curves = []
    for kind, seeds in (("logistic", (11, 23, 37)), ("mlp", (11, 23))):
        for seed in seeds:
            order = sorted(groups)
            random.Random(seed).shuffle(order)
            for fraction in (0.25, 0.50, 0.75, 1.0):
                subset = [row for group in order[:max(1, round(len(order) * fraction))] for row in groups[group]]
                vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
                vectorizer.fit([row["question"] + " " + row["observed_text"] for row in subset])
                x_train = features(subset, vectorizer, labels)
                x_validation = features(validation, vectorizer, labels)
                target = [labels.index(row["target"]) for row in subset]
                model = (LogisticRegression(max_iter=300, random_state=seed) if kind == "logistic" else
                         MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=80, early_stopping=True,
                                       n_iter_no_change=4, random_state=seed))
                model.fit(x_train, target)
                predictions = [labels[index] for index in model.predict(x_validation)]
                result = {"model": kind, "seed": seed, "fraction": fraction, "groups": round(len(order) * fraction),
                          "states": len(subset), "seen_classes": len(set(target)),
                          "validation": evaluate(validation, predictions)}
                curves.append(result)
                print(kind, seed, fraction, result["validation"]["all"]["ready"], flush=True)
    summary = {}
    for kind in ("logistic", "mlp"):
        summary[kind] = {}
        for fraction in (0.25, 0.50, 0.75, 1.0):
            matches = [row for row in curves if row["model"] == kind and row["fraction"] == fraction]
            summary[kind][str(fraction)] = {
                segment: {"ready_mean": round(float(np.mean([row["validation"][segment]["ready"] for row in matches])), 4),
                          "ready_min": min(row["validation"][segment]["ready"] for row in matches),
                          "ready_max": max(row["validation"][segment]["ready"] for row in matches)}
                for segment in ("all", "new_cohort", "non_pubmed", "source_switch")
            }
    report = {"data_files": [str(path.resolve()) for path in args.datasets], "skipped": skipped,
              "test_audit": test_audit, "learning_curve": summary, "runs": curves,
              "caveat": "Test split is diagnosed once; curves use validation only. MLP internal early stopping is state-random, not group-aware."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("report", args.output)


if __name__ == "__main__":
    main()
