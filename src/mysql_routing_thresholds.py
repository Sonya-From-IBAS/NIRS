"""Fit selective routing limits from grouped out-of-fold predictions."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from operator import itemgetter

from mysql_ml_evaluation import CLASSES


SCORES = ("best_score", "top2_gap")
MODES = ("global", "by_predicted")


@dataclass(frozen=True)
class Prefix:
    threshold: float | None = None
    rows: int = 0
    errors: int = 0
    false_legit: int = 0


def _bucket(label):
    return "legit" if label == "legit" else "other"


def _score(row, score):
    value = float(row[score])
    if not isfinite(value):
        raise ValueError(f"{score} must be finite")
    return value


def _prefixes(observations):
    """Keep the smallest achievable prefix for every attained number of errors."""
    prefixes = [Prefix()]
    rows = errors = false_legit = 0
    observations.sort(key=itemgetter(0))
    for score, tied in groupby(observations, key=itemgetter(0)):
        for _, error, missed in tied:
            rows += 1
            errors += error
            false_legit += missed
        # A longer prefix only improves eligibility when it catches more errors.
        if errors > prefixes[-1].errors:
            prefixes.append(Prefix(score, rows, errors, false_legit))
    return prefixes


def _policy(buckets, prefixes, score, mode, budget_percent, budget_rows):
    return {
        "score": score,
        "mode": mode,
        "budget_percent": budget_percent,
        "budget_rows": budget_rows,
        "thresholds": {name: prefix.threshold for name, prefix in zip(buckets, prefixes, strict=True)},
        "routed_rows": sum(prefix.rows for prefix in prefixes),
        "routed_errors": sum(prefix.errors for prefix in prefixes),
        "routed_false_legit": sum(prefix.false_legit for prefix in prefixes),
    }


def select_policy(rows, score, mode, budget_percent):
    """Maximize routed ML errors under an OOF budget while keeping tied scores together."""
    if score not in SCORES or mode not in MODES:
        raise ValueError("Unsupported routing score or threshold layout")
    if not isinstance(budget_percent, int) or not 0 <= budget_percent <= 100:
        raise ValueError("Budget must be a whole percentage from 0 to 100")
    buckets = {"global": []} if mode == "global" else {"legit": [], "other": []}
    total = 0
    for row in rows:
        predicted, target = row["predicted"], row["target_class"]
        if predicted not in CLASSES or target not in CLASSES:
            raise ValueError("Invalid five-class prediction or target")
        key = "global" if mode == "global" else _bucket(predicted)
        error = predicted != target
        buckets[key].append((_score(row, score), error, error and predicted == "legit"))
        total += 1
    if not total:
        raise ValueError("Threshold fitting requires out-of-fold predictions")
    budget_rows = total * budget_percent // 100
    if mode == "global":
        chosen = next(prefix for prefix in reversed(_prefixes(buckets["global"])) if prefix.rows <= budget_rows)
        return _policy(buckets, (chosen,), score, mode, budget_percent, budget_rows)

    legit_prefixes = _prefixes(buckets["legit"])
    other_prefixes = _prefixes(buckets["other"])
    other_sizes = [prefix.rows for prefix in other_prefixes]
    best_rank = (0, 0, 0)
    chosen = (legit_prefixes[0], other_prefixes[0])
    for legit in legit_prefixes:
        remaining = budget_rows - legit.rows
        if remaining < 0:
            break
        other = other_prefixes[bisect_right(other_sizes, remaining) - 1]
        rank = (legit.errors + other.errors, legit.false_legit, -(legit.rows + other.rows))
        if rank > best_rank:
            best_rank, chosen = rank, (legit, other)
    return _policy(buckets, chosen, score, mode, budget_percent, budget_rows)


def route(policy, row):
    """Use a fitted policy on one prediction using only its class and confidence."""
    key = "global" if policy["mode"] == "global" else _bucket(row["predicted"])
    limit = policy["thresholds"][key]
    return limit is not None and _score(row, policy["score"]) <= limit
