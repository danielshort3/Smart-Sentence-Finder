"""Pool and score the six new Alice questions, with ranks hidden from reviewers."""

import math
import random
import statistics
from typing import Any

K = 5
Row = dict[str, Any]
Ranks = dict[str, dict[str, list[int]]]
Labels = dict[str, dict[int, int]]


def local_ranks(cases: list[Row], passages: list[str]) -> Ranks:
    """Recompute top fives. Only this path loads ML dependencies."""
    import numpy as np

    from retrieval_review import scorers

    models = scorers(passages)
    return {
        str(case["id"]): {
            model: np.argsort(-score(case["query"]), kind="stable")[:K].tolist()
            for model, score in models.items()
        }
        for case in cases
    }


def pool(cases: list[Row], ranks: Ranks) -> dict[str, dict[str, int]]:
    """Pool the target and every model's top five, then shuffle reproducibly."""
    rng = random.Random(20261212)
    result = {}
    for case in cases:
        key = str(case["id"])
        candidates = {case["target"]}
        for order in ranks[key].values():
            if len(order) != K:
                raise ValueError("Expected five results per model")
            candidates.update(order)
        ids = sorted(candidates)
        rng.shuffle(ids)
        result[key] = {chr(65 + i): index for i, index in enumerate(ids)}
    return result


def packet(
    cases: list[Row], passages: list[str], mapping: dict[str, dict[str, int]]
) -> list[Row]:
    """Hide models, target identities, passage IDs and retrieval order."""
    return [
        {
            "id": case["id"],
            "query": case["query"],
            "candidates": [
                {"code": code, "text": passages[index].replace("\ufffd", "'")}
                for code, index in mapping[str(case["id"])].items()
            ],
        }
        for case in cases
    ]


def decode(
    grades: dict[str, dict[str, int]], mapping: dict[str, dict[str, int]]
) -> Labels:
    """Require a complete 0/1/2 grade for every candidate."""
    if grades.keys() != mapping.keys():
        raise ValueError("Question set mismatch")
    labels = {}
    for key, candidates in mapping.items():
        if grades[key].keys() != candidates.keys():
            raise ValueError("Candidate set mismatch")
        if any(type(g) is not int or g not in (0, 1, 2) for g in grades[key].values()):
            raise ValueError("Each grade must be 0, 1 or 2")
        labels[key] = {index: grades[key][code] for code, index in candidates.items()}
    return labels


def _dcg(grades: list[int]) -> float:
    return sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades[:K]))


def evaluate(cases: list[Row], ranks: Ranks, labels: Labels, model: str) -> Row:
    """Score complete six-question coverage only, against one judged pool."""
    orders = [ranks[str(c["id"])].get(model) for c in cases]
    n = sum(bool(order) for order in orders)
    if n != len(cases):
        return {"returned": n, "reason": "incomplete run"}
    missing = 0
    precision, ndcg = [], []
    hits = 0
    for case, order in zip(cases, orders):
        known = labels[str(case["id"])]
        missing += len(set(order) - known.keys())
        if missing:
            continue
        # A duplicate sentence occupies a slot but earns no further credit.
        grades = [
            known[index] if index not in order[:i] else 0
            for i, index in enumerate(order)
        ]
        hits += 2 in grades
        precision.append(sum(g > 0 for g in grades) / K)
        ideal = _dcg(sorted(known.values(), reverse=True))
        ndcg.append(_dcg(grades) / ideal if ideal else 0.0)
    if missing:
        return {"returned": n, "unjudged": missing}
    return {
        "returned": n,
        "direct_answer_hits_at_5": hits,
        "precision_at_5": round(statistics.mean(precision), 4),
        "ndcg_at_5": round(statistics.mean(ndcg), 4),
    }
