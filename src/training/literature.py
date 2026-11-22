"""Collect search branches and fit a supervised action ranker."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable

import numpy as np

from ..execution.literature import LEXICAL_COVERAGE, STRATEGIES, LiteratureSearch, SearchState
from ..infrastructure.nets import make_trunk


@dataclass(frozen=True)
class Branch:
    action: int
    features: np.ndarray
    hits: int
    retrieved: int
    children: tuple[Branch, ...]

    @property
    def target(self) -> float:
        # At the first decision, credit an action for enabling a useful follow-up.
        return max((child.hits for child in self.children), default=self.hits) + 0.1 * self.hits


@dataclass(frozen=True)
class SearchCase:
    question_id: str
    gold_count: int
    branches: tuple[Branch, ...]


def collect_case(question_id: str, search: LiteratureSearch, gold: frozenset[str]) -> SearchCase:
    if not gold:
        raise ValueError("A search case requires at least one reference PMID")

    def visit(state: SearchState, depth: int) -> tuple[Branch, ...]:
        actions = search.options(state)
        features = search.features(state, actions)
        branches = []
        for action, vector in zip(actions, features):
            next_state = search.advance(state, action)
            branches.append(Branch(
                action, vector,
                sum(search.index.pmids[doc] in gold for doc in next_state.seen),
                len(next_state.seen), visit(next_state, depth - 1) if depth > 1 else (),
            ))
        return tuple(branches)

    return SearchCase(question_id, len(gold), visit(SearchState(), 2))


def preferences(cases: list[SearchCase]) -> tuple[np.ndarray, np.ndarray, int]:
    better, worse = [], []
    decisions = 0
    for case in cases:
        for options in (case.branches, *(branch.children for branch in case.branches)):
            if max(option.target for option in options) > min(option.target for option in options):
                decisions += 1
            for left, right in combinations(options, 2):
                if left.target == right.target:
                    continue
                preferred, other = (left, right) if left.target > right.target else (right, left)
                better.append(preferred.features)
                worse.append(other.features)
    if not better:
        raise ValueError("No informative candidate comparisons in the training split")
    return np.stack(better), np.stack(worse), decisions


Choose = Callable[[tuple[Branch, ...], int], Branch]


def evaluate(cases: list[SearchCase], choose: Choose) -> tuple[dict[str, float], list[int]]:
    first = [choose(case.branches, 0) for case in cases]
    final = [choose(branch.children, 1) for branch in first]
    size = len(cases)
    metrics = {
        "first_round_recall": sum(branch.hits / case.gold_count for branch, case in zip(first, cases)) / size,
        "citation_recall": sum(branch.hits / case.gold_count for branch, case in zip(final, cases)) / size,
        "any_citation": sum(branch.hits > 0 for branch in final) / size,
        "all_citations": sum(branch.hits == case.gold_count for branch, case in zip(final, cases)) / size,
        "mean_articles": sum(branch.retrieved for branch in final) / size,
    }
    return metrics, [branch.hits for branch in final]


def oracle_recall(cases: list[SearchCase]) -> float:
    return sum(
        max(child.hits for branch in case.branches for child in branch.children) / case.gold_count
        for case in cases
    ) / len(cases)


def fixed_route(first: int, second: int) -> Choose:
    def select(options: tuple[Branch, ...], round_index: int) -> Branch:
        prefer = second if round_index else first
        return next((option for option in options if option.action == prefer), options[0])

    return select


def heuristic(options: tuple[Branch, ...], round_index: int) -> Branch:
    if round_index:
        order = (3, 2, 1, 0)
    else:
        order = (1, 2, 0, 3) if options[0].features[LEXICAL_COVERAGE] < 0.35 else (2, 0, 1, 3)
    return min(options, key=lambda option: order.index(option.action))


def best_fixed_route(validation: list[SearchCase]) -> tuple[int, int]:
    routes = [(a, b) for a in range(len(STRATEGIES) - 1) for b in range(len(STRATEGIES)) if a != b]
    return max(routes, key=lambda route: evaluate(validation, fixed_route(*route))[0]["citation_recall"])


def make_ranker(torch, input_dim: int, hidden_dim: int):
    return torch.nn.Sequential(make_trunk(torch, input_dim, hidden_dim), torch.nn.Linear(hidden_dim, 1))


def model_policy(torch, model, cases: list[SearchCase]) -> Choose:
    branches = [branch for case in cases for first in case.branches for branch in (first, *first.children)]
    with torch.no_grad():
        scores = model(torch.as_tensor(np.stack([branch.features for branch in branches]))).flatten().tolist()
    predicted = {id(branch): score for branch, score in zip(branches, scores)}
    return lambda options, _: max(options, key=lambda option: predicted[id(option)])


def fit_ranker(torch, train: list[SearchCase], validation: list[SearchCase], *, seed: int, epochs: int,
               hidden_dim: int):
    good, bad, decisions = preferences(train)
    print(f"Training on {len(train)} questions, {decisions} informative states, {len(good)} comparisons", flush=True)
    torch.manual_seed(seed)
    model = make_ranker(torch, good.shape[1], hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    good, bad = torch.from_numpy(good), torch.from_numpy(bad)
    best_metrics = (-1.0, -1.0)
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(good)).split(256):
            difference = model(good[indices]) - model(bad[indices])
            loss = torch.nn.functional.softplus(-difference).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        metrics, _ = evaluate(validation, model_policy(torch, model, validation))
        key = (metrics["citation_recall"], metrics["first_round_recall"])
        if key > best_metrics:
            best_metrics = key
            best_epoch = epoch
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch}: validation citation recall {key[0]:.3f}", flush=True)
    model.load_state_dict(best_state)
    return model, {"comparisons": len(good), "informative_states": decisions, "best_epoch": best_epoch,
                   "validation_citation_recall": best_metrics[0]}
