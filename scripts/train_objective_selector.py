#!/usr/bin/env python3
"""Train and evaluate a query-only MLP selector for two-round PubMed retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.objective import grouped_splits, load_objective_questions
from src.execution.literature import STRATEGIES, LiteratureIndex, LiteratureSearch, load_articles
from src.infrastructure.embedder import SentenceEmbedder
from src.infrastructure.nets import require_torch
from src.training.literature import (
    best_fixed_route, collect_case, evaluate, fit_ranker, fixed_route, heuristic, make_ranker, model_policy,
    oracle_recall,
)


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def embeddings(args, articles, questions, data_hash: str, corpus_hash: str) -> tuple[np.ndarray, np.ndarray]:
    model_dir = Path(args.embedding_model)
    weights = [model_dir / name for name in ("model.safetensors", "pytorch_model.bin")]
    model_hash = next((digest(path) for path in weights if path.is_file()),
                      hashlib.sha256(args.embedding_model.encode()).hexdigest())
    cache_file = args.output_dir / f"embeddings-{data_hash[:12]}-{corpus_hash[:12]}-{model_hash[:12]}.npz"
    if cache_file.is_file():
        with np.load(cache_file, allow_pickle=False) as cache:
            return cache["articles"], cache["questions"]

    encoder = SentenceEmbedder(args.embedding_model, device=args.embedding_device)
    print(f"Encoding {len(articles)} articles and {len(questions)} questions", flush=True)
    article_vectors = encoder.encode_batch([article.text for article in articles])
    question_vectors = encoder.encode_batch([question.question for question in questions])
    temp = cache_file.with_suffix(".tmp.npz")
    np.savez_compressed(temp, articles=article_vectors, questions=question_vectors)
    temp.replace(cache_file)
    return article_vectors, question_vectors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--embedding-device", default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--epochs", default=40, type=int)
    parser.add_argument("--hidden-dim", default=64, type=int)
    parser.add_argument("--top-k", default=5, type=int)
    args = parser.parse_args()
    if min(args.epochs, args.hidden_dim, args.top_k) < 1:
        parser.error("--epochs, --hidden-dim and --top-k must be positive")

    torch = require_torch()
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_questions = load_objective_questions(args.dataset)
    splits = grouped_splits(all_questions, args.seed)
    questions = [question for question in all_questions if question.pmids]
    articles = load_articles(args.corpus)
    data_hash, corpus_hash = digest(args.dataset), digest(args.corpus)
    article_vectors, question_vectors = embeddings(args, articles, questions, data_hash, corpus_hash)
    index = LiteratureIndex(articles, article_vectors)
    vectors = {question.question_id: embedding for question, embedding in zip(questions, question_vectors, strict=True)}
    cases = {}
    memberships = {}
    for name, rows in splits.items():
        cases[name] = [collect_case(
            question.question_id,
            LiteratureSearch(index, question.question, vectors[question.question_id], args.top_k),
            question.pmids,
        ) for question in rows if question.pmids]
        if not cases[name]:
            raise ValueError(f"There are no PubMed-cited questions in the {name} split")
        memberships[name] = [case.question_id for case in cases[name]]
        print(f"Prepared {len(cases[name])} {name} questions", flush=True)

    model, training = fit_ranker(torch, cases["train"], cases["validation"], seed=args.seed,
                                 epochs=args.epochs, hidden_dim=args.hidden_dim)
    checkpoint = args.output_dir / "objective-selector.pt"
    input_dim = len(cases["train"][0].branches[0].features)
    torch.save({"input_dim": input_dim, "hidden_dim": args.hidden_dim, "top_k": args.top_k,
                "strategies": list(STRATEGIES), "state_dict": model.state_dict()}, checkpoint)
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    reloaded = make_ranker(torch, artifact["input_dim"], artifact["hidden_dim"])
    reloaded.load_state_dict(artifact["state_dict"])
    reloaded.eval()

    route = best_fixed_route(cases["validation"])
    test = cases["test"]
    rule_metrics, rule_hits = evaluate(test, heuristic)
    fixed_metrics, fixed_hits = evaluate(test, fixed_route(*route))
    mlp_metrics, mlp_hits = evaluate(test, model_policy(torch, reloaded, test))
    indexed_pmids = set(index.pmids)
    report = {
        "dataset_sha256": data_hash, "corpus_sha256": corpus_hash,
        "dataset_questions": len(all_questions), "pubmed_questions": len(questions),
        "corpus_articles": len(articles), "articles_with_abstract": sum(bool(article.abstract) for article in articles),
        "indexed_cited_pmids": len(indexed_pmids & {pmid for question in questions for pmid in question.pmids}),
        "cited_pmids": len({pmid for question in questions for pmid in question.pmids}),
        "split_sizes": {name: len(rows) for name, rows in cases.items()},
        "embedding_model": args.embedding_model, "seed": args.seed, "epochs": args.epochs,
        "hidden_dim": args.hidden_dim, "model_parameters": sum(p.numel() for p in reloaded.parameters()),
        "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
        "search_rounds": 2, "articles_per_round": args.top_k,
        "training": training, "fixed_route": [STRATEGIES[action] for action in route],
        "test_oracle_citation_recall": oracle_recall(test),
        "test": {"heuristic": rule_metrics, "fixed": fixed_metrics, "mlp": mlp_metrics},
        "paired_test": {
            name: {"wins": sum(mlp > baseline for mlp, baseline in zip(mlp_hits, baseline_hits)),
                   "ties": sum(mlp == baseline for mlp, baseline in zip(mlp_hits, baseline_hits)),
                   "losses": sum(mlp < baseline for mlp, baseline in zip(mlp_hits, baseline_hits))}
            for name, baseline_hits in (("heuristic", rule_hits), ("fixed", fixed_hits))
        },
    }
    (args.output_dir / "split.json").write_text(json.dumps(memberships, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
