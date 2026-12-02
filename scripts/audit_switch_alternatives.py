"""Audit executed alternatives against explicit question needs and rescore a pilot."""

import argparse
import json
from pathlib import Path


# Each entry names one question need and evidence that the replay must actually
# contain. These are partial-coverage positives, not claims of answer sufficiency.
GRAPH_CHECKS = {
    2: ("IL6, IL6R and JAK1 share a stored cytokine-mediated process", [
        ("IL6", "cytokine-mediated signaling pathway", "bioprocess_protein"),
        ("IL6R", "cytokine-mediated signaling pathway", "bioprocess_protein"),
        ("JAK1", "cytokine-mediated signaling pathway", "bioprocess_protein")]),
    7: ("Stored protein interactions for both ASD-risk genes", [
        ("CHD8", "IKZF5", "protein_protein"), ("SCN2A", "SCN2B", "protein_protein")]),
    14: ("Stored CFTR associations with SLC26A9 and NEDD4", [
        ("CFTR", "SLC26A9", "protein_protein"), ("CFTR", "NEDD4", "protein_protein")]),
    18: ("Stored IL6-IL6R-JAK1 protein links", [
        ("IL6", "IL6R", "protein_protein"), ("IL6R", "JAK1", "protein_protein")]),
    21: ("Stored EDN1 links with both receptors", [
        ("EDN1", "EDNRA", "protein_protein"), ("EDN1", "EDNRB", "protein_protein")]),
    22: ("Stored CFTR-SLC26A9 association; ENaC link remains unresolved", [
        ("CFTR", "SLC26A9", "protein_protein")]),
    27: ("Stored TNF-myocarditis association; CD27 link remains unresolved", [
        ("TNF", "myocarditis", "disease_protein")]),
    29: ("Stored infliximab-TNF association", [
        ("Infliximab", "TNF", "drug_protein")]),
}
DOCUMENT_CHECKS = {
    1: ("EGPA anti-IL5 treatment efficacy and adverse events", "38393328", ["mepolizumab", "remission", "adverse events"]),
    17: ("GALAD diagnostic sensitivity and specificity", "27936479", ["GALAD", "sensitivity", "specificity"]),
    23: ("HSV multiplex PCR versus culture sensitivity", "10598085", ["PCR", "culture", "sensitivity"]),
}


def evidence_for(case, branches):
    if case in GRAPH_CHECKS:
        need, checks = GRAPH_CHECKS[case]
        refs = []
        actions = set()
        for left, right, relation in checks:
            matching = [
                (branch, witness) for branch in branches for witness in branch.get("witnesses", [])
                if witness["relation"] == relation and {witness["head"], witness["tail"]} == {left, right}
            ]
            if not matching:
                raise ValueError(f"Case {case}: missing executed graph witness {left}-{right}")
            branch, witness = matching[0]
            refs.append(witness["record_id"])
            actions.add(branch["candidate_action"])
        return need, sorted(refs), sorted(actions)
    if case in DOCUMENT_CHECKS:
        need, pmid, terms = DOCUMENT_CHECKS[case]
        matches = [(branch, record) for branch in branches for record in branch.get("records", [])
                   if record.get("id") == pmid and all(term.casefold() in record.get("abstract", "").casefold()
                                                        for term in terms)]
        if not matches:
            raise ValueError(f"Case {case}: required PMID/abstract terms were not observed")
        return need, ["pmid:" + pmid], [matches[0][0]["candidate_action"]]
    return "Evidence relevance requires more review", [], []


def source(action):
    return action.rsplit("|", 1)[-1] if action != "control:stop" else "stop"


def local_no_gain(case, branches):
    """Only the exact executed action and arguments can be marked no-gain."""
    if case != 22:
        return []
    matches = [branch for branch in branches
               if branch["candidate_action"] == "graph.relations|primekg"
               and branch["semantic_args"] == {"entity": "CFTR", "target": "SCNN1B"}
               and branch["status"] == "succeeded" and branch["record_count"] == 0]
    if len(matches) != 1:
        raise ValueError("Case 22: expected one empty CFTR-SCNN1B lookup")
    return [{"action": matches[0]["candidate_action"], "semantic_args": matches[0]["semantic_args"],
             "scope": "no stored edge returned in this PrimeKG snapshot; no biological absence claim"}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--reference-audit", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    observations = {item["sample_id"]: item for line in args.observations.open(encoding="utf-8")
                    if (item := json.loads(line))}
    references = [json.loads(line) for line in args.reference_audit.open(encoding="utf-8")]
    reviewed = []
    counts = {"reference_action_hit": 0, "reference_source_hit": 0,
              "expanded_action_hit": 0, "expanded_source_hit": 0}
    for reference in references:
        sample_id = reference["sample_id"]
        observed = observations.get(sample_id)
        case = observed["case"] if observed else None
        need, refs, actions = evidence_for(case, observed["branches"]) if observed else ("Not replayed", [], [])
        no_gain = local_no_gain(case, observed["branches"]) if observed else []
        prediction = reference["model_prediction"]
        ready = set(reference["acceptable_actions"])
        reference_source = source(reference["reference_action"])
        counts["reference_action_hit"] += prediction in ready
        counts["reference_source_hit"] += source(prediction) == reference_source
        counts["expanded_action_hit"] += prediction in ready | set(actions)
        counts["expanded_source_hit"] += source(prediction) in {reference_source} | {source(action) for action in actions}
        reviewed.append({"sample_id": sample_id, "case": case, "review_status": "verified_partial_positive" if actions else "unknown",
                         "question_need": need, "evidence_refs": refs, "additional_positive_actions": actions,
                         "verified_local_no_gain": no_gain,
                         "limitation": "One need is supported; this does not establish a sufficient answer or globally optimal action." if actions else "No positive or negative inference made."})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "reviewed-alternatives.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reviewed), encoding="utf-8")
    report = {"states": len(references), "executed_cases": len(observations),
              "verified_partial_positive_cases": sum(bool(row["additional_positive_actions"]) for row in reviewed),
              "unknown_cases": sum(not row["additional_positive_actions"] for row in reviewed),
              "confirmed_negative_source_cases": 0,
              "verified_local_no_gain_actions": sum(len(row["verified_local_no_gain"]) for row in reviewed),
              "mlp": counts,
              "interpretation": "Expanded scores are lower-bound hits after adding executed and evidenced alternatives; unknown actions may also be valid."}
    (args.output_dir / "alternative-audit-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
