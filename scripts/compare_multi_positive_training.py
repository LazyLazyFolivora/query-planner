"""Compare single-target and set-valued next-action training on fixed groups."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import hstack, csr_matrix
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer

from build_switch_coverage_pilot import select
from diagnose_planner_minimal import evaluate, features, source
from train_planner_minimal import load


def train_softmax(x, positive_mask, target_ids, set_weight, regularization=0.0001, maxiter=250):
    """Blend next-target NLL with set-valued NLL, using the same features."""
    n, width = x.shape
    classes = positive_mask.shape[1]
    if positive_mask.shape[0] != n or not np.all(positive_mask.any(axis=1)):
        raise ValueError("Every training state needs at least one positive class")
    if not 0 <= set_weight <= 1 or len(target_ids) != n:
        raise ValueError("Invalid target labels or set weight")
    if not np.all(positive_mask[np.arange(n), target_ids]):
        raise ValueError("The reference target must be in the acceptable action set")
    x = x.astype(np.float64)

    def loss_gradient(flat):
        weights = flat.reshape(width, classes)
        logits = np.asarray(x @ weights)
        all_norm = logsumexp(logits, axis=1)
        positive_logits = np.where(positive_mask, logits, -np.inf)
        positive_norm = logsumexp(positive_logits, axis=1)
        target_logits = logits[np.arange(n), target_ids]
        loss = np.mean(all_norm - (1 - set_weight) * target_logits - set_weight * positive_norm)
        loss += 0.5 * regularization * np.sum(weights * weights)
        all_prob = np.exp(logits - all_norm[:, None])
        positive_prob = np.exp(positive_logits - positive_norm[:, None])
        residual = all_prob - set_weight * positive_prob
        residual[np.arange(n), target_ids] -= 1 - set_weight
        gradient = np.asarray(x.T @ residual) / n + regularization * weights
        return float(loss), gradient.ravel()

    fitted = minimize(loss_gradient, np.zeros(width * classes), method="L-BFGS-B",
                      jac=True, options={"maxiter": maxiter, "ftol": 1e-7})
    return fitted.x.reshape(width, classes), {"iterations": fitted.nit, "converged": bool(fitted.success),
                                              "objective": round(float(fitted.fun), 6)}


def mask_for(rows, label_index):
    mask = np.zeros((len(rows), len(label_index)), dtype=bool)
    for position, row in enumerate(rows):
        for action in row["ready"]:
            if action in label_index:
                mask[position, label_index[action]] = True
    return mask


def fixed_pilot(rows, reviewed_path):
    reviewed = {item["sample_id"]: item for line in reviewed_path.open(encoding="utf-8")
                if (item := json.loads(line))}
    pilot_rows, _ = select(rows, 30, 42)
    selected = {row["sample"]: row for row in pilot_rows}
    if len(selected) != 30 or len({row["group"] for row in selected.values()}) != 30:
        raise ValueError("Expected the 30-group validation pilot")
    if set(selected) != set(reviewed):
        raise ValueError("Reviewed pilot does not match selected validation states")
    return selected, reviewed


def pilot_score(selected, reviewed, predictions):
    result = {"states": len(predictions), "reference_ready": 0, "expanded_action": 0,
              "reference_source": 0, "expanded_source": 0}
    for sample_id, predicted in predictions.items():
        row, audit = selected[sample_id], reviewed[sample_id]
        extra = set(audit["additional_positive_actions"])
        result["reference_ready"] += predicted in row["ready"]
        result["expanded_action"] += predicted in row["ready"] | extra
        result["reference_source"] += source(predicted) == source(row["target"])
        result["expanded_source"] += source(predicted) in {source(row["target"])} | {source(a) for a in extra}
    return result


def source_mass_predictions(matrix, weights, labels):
    """Choose a source by summed action probability, then its top action."""
    probabilities = softmax(np.asarray(matrix @ weights), axis=1)
    groups = {}
    for position, action in enumerate(labels):
        groups.setdefault(source(action), []).append(position)
    sources = list(groups)
    mass = np.column_stack([probabilities[:, groups[name]].sum(axis=1) for name in sources])
    result = []
    for row_index, source_index in enumerate(mass.argmax(axis=1)):
        actions = groups[sources[source_index]]
        result.append(labels[max(actions, key=lambda index: probabilities[row_index, index])])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--reviewed-pilot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-output-dir", type=Path)
    args = parser.parse_args()
    rows, skipped = load(args.datasets)
    train, validation, test = (rows[name] for name in ("train", "validation", "test"))
    labels = sorted({row["target"] for row in train})
    label_index = {value: position for position, value in enumerate(labels)}
    vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
    vectorizer.fit([row["question"] + " " + row["observed_text"] for row in train])
    matrices = {name: hstack((features(items, vectorizer, labels), csr_matrix(np.ones((len(items), 1)))), format="csr")
                for name, items in rows.items()}
    selected, reviewed = fixed_pilot(validation, args.reviewed_pilot)
    variants = {}
    target_ids = np.array([label_index[row["target"]] for row in train])
    mask = mask_for(train, label_index)
    for mode, set_weight in (("single", 0.0), ("mixed", 0.5), ("ready_set", 1.0)):
        weights, fit = train_softmax(matrices["train"], mask, target_ids, set_weight)
        if mode == "ready_set" and args.model_output_dir:
            args.model_output_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"kind": "linear-ready-set-v1", "weights": weights,
                         "vectorizer": vectorizer, "labels": labels},
                        args.model_output_dir / "selector.joblib")

        def predict(name):
            return [labels[index] for index in np.asarray(matrices[name] @ weights).argmax(axis=1)]

        val_pred, test_pred = predict("validation"), predict("test")
        pilot_pred = {(row["sample"], row["target_step_id"], tuple(row["history_step_ids"])): pred
                      for row, pred in zip(validation, val_pred)}
        pilot_pred = {sample_id: pilot_pred[(row["sample"], row["target_step_id"], tuple(row["history_step_ids"]))]
                      for sample_id, row in selected.items()}
        variants[mode] = {"fit": fit, "set_weight": set_weight,
                          "validation": evaluate(validation, val_pred),
                          "test": evaluate(test, test_pred),
                          "pilot": pilot_score(selected, reviewed, pilot_pred),
                          "pilot_predictions": [
                              {"sample_id": sample_id, "prediction": pilot_pred[sample_id],
                               "reference_target": row["target"],
                               "reference_ready": pilot_pred[sample_id] in row["ready"],
                               "verified_additional": pilot_pred[sample_id] in reviewed[sample_id]["additional_positive_actions"]}
                              for sample_id, row in selected.items()
                          ]}
        if mode == "ready_set":
            validation_mass = source_mass_predictions(matrices["validation"], weights, labels)
            test_mass = source_mass_predictions(matrices["test"], weights, labels)
            pilot_mass_all = {(row["sample"], row["target_step_id"], tuple(row["history_step_ids"])): pred
                              for row, pred in zip(validation, validation_mass)}
            pilot_mass = {sample_id: pilot_mass_all[(row["sample"], row["target_step_id"],
                                                     tuple(row["history_step_ids"]))]
                          for sample_id, row in selected.items()}
            variants[mode]["source_mass_decoding"] = {
                "validation": evaluate(validation, validation_mass),
                "test": evaluate(test, test_mass),
                "pilot": pilot_score(selected, reviewed, pilot_mass),
            }
    report = {"states": {name: len(items) for name, items in rows.items()}, "classes": len(labels),
              "train_multi_positive_states": int(sum(len(row["ready"] & set(labels)) > 1 for row in train)),
              "regularization": 0.0001, "maxiter": 250, "skipped": skipped,
              "experimental_model_dir": str(args.model_output_dir) if args.model_output_dir else None,
              "variants": variants,
              "interpretation": "Both models share features, groups and optimizer. ready_set uses documented acceptable classes; validation pilot contains verified extra positives only for evaluation. Test remains reference-plan-only."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({mode: {"fit": value["fit"], "validation_switch": value["validation"]["source_switch"],
                             "test_switch": value["test"]["source_switch"], "pilot": value["pilot"],
                             "source_mass_test_switch": value.get("source_mass_decoding", {}).get("test", {}).get("source_switch")}
                      for mode, value in variants.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
