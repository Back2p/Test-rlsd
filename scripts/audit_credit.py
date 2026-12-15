#!/usr/bin/env python3
"""Compare teacher rankings against verifier-preferred actions on fixed benign states.

Consumes precomputed action log-probs; never runs models, tasks, or commands.
One JSONL row per state; see ALGORITHM_AUDIT.md for the scoring protocol.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import fmean


def score(values):
    if not isinstance(values, list) or not values:
        raise ValueError("expected nonempty action-token log-probs")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value > 0 for value in values):
        raise ValueError("invalid action-token log-prob")
    return fmean(values)


def gap(arm):
    return score(arm["preferred"]) - score(arm["alternative"])


def win(margin):
    if abs(margin) <= 1e-8:
        return .5
    return float(margin > 0)


def analyze(rows, *, resamples=2000, seed=42):
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        key = (row["task_id"], row["state_id"])
        if any(not isinstance(x, str) or not x.strip() for x in key) or key in seen:
            raise ValueError("invalid or duplicate task/state identifier")
        seen.add(key)
        if row["oracle_context_tokens"] != row["placebo_context_tokens"] or (
            type(row["oracle_context_tokens"]) is not int or row["oracle_context_tokens"] <= 0
        ):
            raise ValueError("real and placebo prompt budgets must match")
        for action in ("preferred", "alternative"):
            ids = row["target_ids"][action]
            if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError("expected valid common target IDs")
            if any(len(row[k][action]) != len(ids) for k in ("student", "oracle", "placebo")):
                raise ValueError("log-prob lengths do not match pinned action targets")
        if row["target_ids"]["preferred"] == row["target_ids"]["alternative"]:
            raise ValueError("candidate actions must differ")
        student, oracle, placebo = [gap(row[k]) for k in ("student", "oracle", "placebo")]
        groups[key[0]].append((win(student), win(oracle - student), win(placebo - student)))
    if not groups or resamples < 1:
        raise ValueError("expected at least one task and one bootstrap draw")
    tasks = [tuple(map(fmean, zip(*groups[key]))) for key in sorted(groups)]
    contrasts = [row[1] - row[2] for row in tasks]
    interval = None
    if len(tasks) >= 2:
        rng = random.Random(seed)
        draws = sorted(fmean(rng.choices(contrasts, k=len(tasks))) for _ in range(resamples))
        interval = [draws[round(.025 * (len(draws)-1))], draws[round(.975 * (len(draws)-1))]]
    return {
        "tasks": len(tasks), "paired_states": len(seen),
        **dict(zip(("student_ranking", "oracle_lift_ranking", "placebo_lift_ranking"), map(fmean, zip(*tasks)))),
        "oracle_minus_placebo_lift_ranking": fmean(contrasts),
        "task_cluster_bootstrap_95_interval": interval,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with args.input.open() as f:
        report = analyze(json.loads(line) for line in f if line.strip())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
