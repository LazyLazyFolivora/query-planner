"""Predict the next action class from a trained planner-minimal selector."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax

from train_planner_minimal import clean_question


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("question")
    parser.add_argument("--history", default="[]", help="JSON array of prior action classes")
    parser.add_argument("--observed-text", default="")
    args = parser.parse_args()
    artifact = joblib.load(args.model_dir / "selector.joblib")
    labels = artifact["labels"]
    history = json.loads(args.history)
    if not isinstance(history, list) or not all(isinstance(item, str) for item in history):
        parser.error("--history must be a JSON array of action-class strings")
    text = clean_question(args.question) + " " + args.observed_text
    vector = artifact["vectorizer"].transform([text])
    counts = np.zeros((1, len(labels)), dtype=np.float32)
    label_index = {value: index for index, value in enumerate(labels)}
    for item in history:
        if item in label_index:
            counts[0, label_index[item]] += 1
    if counts.sum():
        counts /= counts.sum()
    features = hstack((vector, csr_matrix(counts)), format="csr")
    if artifact.get("kind") == "linear-ready-set-v1":
        with_bias = hstack((features, csr_matrix(np.ones((1, 1)))), format="csr")
        probabilities = softmax(np.asarray(with_bias @ artifact["weights"])[0])
    else:
        probabilities = artifact["model"].predict_proba(features)[0]
    top = np.argsort(probabilities)[-5:][::-1]
    print(json.dumps({"action_class": labels[top[0]],
                      "alternatives": [{"action_class": labels[index], "probability": round(float(probabilities[index]), 4)}
                                       for index in top]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
