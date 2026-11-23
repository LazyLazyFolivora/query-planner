#!/usr/bin/env python3
"""Audit training-question trajectories with fixed and adaptive PubMed searches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.objective import ObjectiveQuestion, load_objective_questions
from src.evaluation.pubmed_live import Document, PubMedLive, atomic_write
from src.evaluation.pubmed_review import LocalJsonChatClient, ReviewModel, adaptive_plan, evidence_review, initial_queries


SEARCH_ROUTES = ("fixed", "alias", "gap")
ROUTES = (*SEARCH_ROUTES, "fulltext")


def save_json(path: Path, value: object) -> None:
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def sample_questions(rows: list[ObjectiveQuestion], size: int, seed: int) -> list[ObjectiveQuestion]:
    if size > len(rows):
        raise ValueError("Requested sample exceeds the training question count")
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda row: row.question_id)
    rng.shuffle(rows)
    selected = [row for row in rows if row.difficulty == "hard"][:max(1, size // 10)]
    selected += [row for row in rows if row.difficulty == "medium"][:size // 5]
    easy = defaultdict(list)
    for row in rows:
        if row.difficulty == "easy":
            easy[row.entity_id].append(row)
    entities = list(easy)
    rng.shuffle(entities)
    while len(selected) < size and any(easy.values()):
        for entity in entities:
            if easy[entity] and len(selected) < size:
                selected.append(easy[entity].pop())
    if len(selected) < size:
        remaining = [row for row in rows if row not in selected]
        selected.extend(remaining[:size - len(selected)])
    rng.shuffle(selected)
    return selected


def claim_score(claims: list[dict], documents: set[str]) -> float:
    return sum(any(item["document"] in documents for item in claim["supports"]) for claim in claims) / len(claims)


def run_case(question: ObjectiveQuestion, answer: list, model: ReviewModel, pubmed: PubMedLive,
             limit: int, seed: int) -> dict:
    question_text = question.question
    primary, fixed = initial_queries(model, question_text)
    first_ids = pubmed.search(primary, limit)
    first_docs = pubmed.abstracts(first_ids)
    first = [first_docs[pmid] for pmid in first_ids if pmid in first_docs]
    alias, gap, slot = adaptive_plan(model, question_text, primary, first)
    queries = dict(zip(SEARCH_ROUTES, (fixed, alias, gap), strict=True))
    route_ids = {name: pubmed.search(query, limit) if query else () for name, query in queries.items()}
    novel_ids = tuple(dict.fromkeys(pmid for values in route_ids.values() for pmid in values if pmid not in first_docs))
    second_docs = pubmed.abstracts(novel_ids)
    abstracts = {**first_docs, **second_docs}
    route_docs = {
        name: [abstracts[pmid] for pmid in pmids if pmid not in first_docs and pmid in abstracts]
        for name, pmids in route_ids.items()
    }
    fulltext_doc: Document | None = None
    fulltext_status = "unavailable"
    if slot is not None:
        try:
            fulltext_doc = pubmed.fulltext(first[slot], question_text)
            if fulltext_doc:
                fulltext_status = "ok"
        except HTTPError as exc:
            fulltext_status = "unavailable" if exc.code in {403, 404, 410} else f"http_{exc.code}"
        except (OSError, ValueError) as exc:
            fulltext_status = type(exc).__name__
    route_docs["fulltext"] = [fulltext_doc] if fulltext_doc else []

    pool = {doc.key: doc for doc in [*first, *(doc for docs in route_docs.values() for doc in docs)]}
    randomized = sorted(pool.values(), key=lambda doc: doc.key)
    random.Random(f"{seed}:{question.question_id}").shuffle(randomized)
    reviewed = evidence_review(model, question_text, answer, randomized)
    first_keys = {doc.key for doc in first}
    branches = {}
    for name in ROUTES:
        additions = route_docs[name]
        retrieved = set(first_ids) | set(route_ids.get(name, ()))
        branches[name] = {
            "query": queries.get(name), "new_evidence": [doc.key for doc in additions],
            "retrieved_pmids": sorted(retrieved, key=int),
            "citation_recall": len(question.pmids & retrieved) / len(question.pmids),
            "coverage": claim_score(reviewed["claims"], first_keys | {doc.key for doc in additions}),
            "second_action_status": fulltext_status if name == "fulltext" else ("ok" if queries[name] else "unavailable"),
            "search_calls": 1 + int(bool(queries.get(name))),
            "fulltext_attempts": int(name == "fulltext" and slot is not None),
        }
    return {
        "question_id": question.question_id, "entity_id": question.entity_id, "difficulty": question.difficulty,
        "question": question_text, "answer": answer, "reference_pmids": sorted(question.pmids, key=int),
        "initial_query": primary, "initial_pmids": first_ids, "initial_evidence": sorted(first_keys),
        "initial_coverage": claim_score(reviewed["claims"], first_keys),
        "documents": [asdict(doc) for doc in randomized], "review": reviewed, "routes": branches,
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"questions": 0}
    count = len(rows)
    route_metrics = {}
    for name in ROUTES:
        values = [row["routes"][name] for row in rows]
        route_metrics[name] = {
            "mean_coverage": sum(route["coverage"] for route in values) / count,
            "all_claims": sum(route["coverage"] == 1.0 for route in values),
            "mean_citation_recall": sum(route["citation_recall"] for route in values) / count,
            "mean_search_calls": sum(route["search_calls"] for route in values) / count,
            "fulltext_attempts": sum(route["fulltext_attempts"] for route in values),
            "second_action_status": dict(Counter(route["second_action_status"] for route in values)),
        }
    best = [max(route["coverage"] for route in row["routes"].values()) for row in rows]
    fixed = [row["routes"]["fixed"]["coverage"] for row in rows]
    first = [row["initial_coverage"] for row in rows]
    first_citation = [len(set(row["reference_pmids"]) & set(row["initial_pmids"])) / len(row["reference_pmids"])
                      for row in rows]
    varies = [
        row["initial_coverage"] < 1.0 and len({
            route["coverage"] for route in row["routes"].values() if route["second_action_status"] == "ok"
        }) > 1 for row in rows
    ]
    citation_varies = [
        initial < 1.0 and len({row["routes"][name]["citation_recall"] for name in SEARCH_ROUTES
                             if row["routes"][name]["second_action_status"] == "ok"}) > 1
        for row, initial in zip(rows, first_citation)
    ]
    return {
        "questions": count, "initial_mean_coverage": sum(first) / count,
        "initial_all_claims": sum(score == 1.0 for score in first), "routes": route_metrics,
        "initial_mean_citation_recall": sum(first_citation) / count,
        "initial_all_citations": sum(score == 1.0 for score in first_citation),
        "incomplete_first_with_different_citation_outcomes": sum(citation_varies),
        "incomplete_first_with_different_branch_outcomes": sum(varies),
        "best_branch_mean_coverage": sum(best) / count,
        "best_branch_all_claims": sum(score == 1.0 for score in best),
        "best_beats_fixed": sum(a > b for a, b in zip(best, fixed)),
        "best_completes_where_fixed_did_not": sum(a == 1.0 and b < 1.0 for a, b in zip(best, fixed)),
        "no_branch_found_support": sum(score == 0.0 for score in best),
        "rejected_quotes": sum(row["review"]["rejected_quotes"] for row in rows),
    }


def save_comparison(path: Path, rows: list[dict]) -> None:
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["question_id", "entity_id", "difficulty", "question", "initial_coverage",
                     *ROUTES, "best_route", "best_coverage", "gain_vs_fixed", "fulltext_status",
                     "fixed_citation_recall", "best_citation_recall"])
    for row in rows:
        routes = row["routes"]
        route = max(ROUTES, key=lambda name: routes[name]["coverage"])
        best = routes[route]["coverage"]
        question = row["question"]
        if question.lstrip().startswith(("=", "+", "-", "@")):
            question = "'" + question
        writer.writerow([row["question_id"], row["entity_id"], row["difficulty"], question,
                         row["initial_coverage"], *(routes[name]["coverage"] for name in ROUTES), route,
                         best, best - routes["fixed"]["coverage"], routes["fulltext"]["second_action_status"],
                         routes["fixed"]["citation_recall"], routes[route]["citation_recall"]])
    atomic_write(path, stream.getvalue().encode("utf-8-sig"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--model-port", type=int, required=True, help="Port of a model server bound to 127.0.0.1")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--articles-per-search", type=int, default=3)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, help="Run only this many unfinished questions on this invocation")
    args = parser.parse_args()
    if min(args.sample, args.articles_per_search, args.workers) < 1 or args.limit is not None and args.limit < 1:
        parser.error("Sample, budgets, workers, and limit must be positive")
    if not 1 <= args.model_port <= 65535:
        parser.error("Model port must be in the range 1–65535")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cases_dir = out / "cases"
    cases_dir.mkdir(exist_ok=True)
    client = LocalJsonChatClient(args.model_port, args.model_id)
    training_ids = set(json.loads(args.split.read_text(encoding="utf-8"))["train"])
    selected = sample_questions([
        row for row in load_objective_questions(args.dataset) if row.question_id in training_ids and row.pmids
    ], args.sample, args.seed)
    selected_ids = [row.question_id for row in selected]
    with args.dataset.open(encoding="utf-8-sig") as stream:
        answers = {row["question_id"]: row["answer"] for row in map(json.loads, (line for line in stream if line.strip()))
                   if row["question_id"] in selected_ids}
    manifest = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "protocol": "objective-pubmed-training-audit-v2", "partition": "train",
        "sample_seed": args.seed, "model_id": client.model,
        "articles_per_search": args.articles_per_search, "question_ids": selected_ids,
    }
    manifest_path = out / "sample.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        parser.error("This output directory already contains a different frozen sample or configuration")
    save_json(manifest_path, manifest)

    def case_file(question_id: str) -> Path:
        return cases_dir / (hashlib.sha256(question_id.encode()).hexdigest() + ".json")

    pending = [row for row in selected if not case_file(row.question_id).exists()][:args.limit]
    errors = {}
    model = ReviewModel(client, out / "model-cache")
    pubmed = PubMedLive(out / "pubmed-cache")
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        futures = {
            workers.submit(run_case, row, answers[row.question_id], model, pubmed, args.articles_per_search, args.seed): row
            for row in pending
        }
        for index, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                save_json(case_file(row.question_id), future.result())
                print(f"{index}/{len(pending)} done {row.question_id}", flush=True)
            except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
                errors[row.question_id] = {"type": type(exc).__name__, "message": str(exc)[:250]}
                print(f"{index}/{len(pending)} failed {row.question_id} {type(exc).__name__}", flush=True)

    rows = [json.loads(case_file(qid).read_text(encoding="utf-8")) for qid in selected_ids if case_file(qid).exists()]
    report = {
        "sample_questions": args.sample, "entities": len({row["entity_id"] for row in rows}),
        "sample_difficulty": dict(Counter(row.difficulty for row in selected)),
        "completed": len(rows), "errors_this_invocation": errors,
        "overall": summarize(rows),
        "by_difficulty": {
            name: summarize([row for row in rows if row["difficulty"] == name])
            for name in sorted({row["difficulty"] for row in rows})
        },
    }
    save_json(out / "metrics.json", report)
    save_comparison(out / "comparison.csv", rows)
    print(json.dumps({"completed": len(rows), "sample": args.sample, "overall": report["overall"]}), flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
