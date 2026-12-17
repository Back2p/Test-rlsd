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


def state_metrics(student, oracle, placebo):
    # A better margin need not change the ranking: -2 -> -1 is still wrong.
    s, o, p = map(win, (student, oracle, placebo))
    return {
        "student_ranking": s, "oracle_ranking": o, "placebo_ranking": p,
        "oracle_vs_placebo_margin_win_rate": win(oracle - placebo),
        # Strict switches as a share of all states; ties are not switches.
        "oracle_fix_share": float(s == 0 and o == 1),
        "oracle_regression_share": float(s == 1 and o == 0),
        "placebo_fix_share": float(s == 0 and p == 1),
        "placebo_regression_share": float(s == 1 and p == 0),
        # Legacy fields measure movement relative to student, NOT accuracy.
        "oracle_lift_ranking": win(oracle - student),
        "placebo_lift_ranking": win(placebo - student),
    }


def task_interval(contrasts, resamples, seed):
    if len(contrasts) < 2:
        return None
    rng = random.Random(seed)
    draws = sorted(fmean(rng.choices(contrasts, k=len(contrasts))) for _ in range(resamples))
    return [draws[round(.025 * (len(draws)-1))], draws[round(.975 * (len(draws)-1))]]


def summarize(groups, resamples, seed):
    fields = next(iter(groups.values()))[0].keys()
    tasks = [{name: fmean(state[name] for state in groups[key]) for name in fields}
             for key in sorted(groups)]
    report = {"tasks": len(tasks), "paired_states": sum(map(len, groups.values()))}
    report.update({name: fmean(t[name] for t in tasks) for name in fields})
    for baseline in ("placebo", "student"):
        name = f"oracle_minus_{baseline}_ranking"
        differences = [t["oracle_ranking"] - t[f"{baseline}_ranking"] for t in tasks]
        report[name] = fmean(differences)
        report[f"{name}_95_interval"] = task_interval(differences, resamples, seed)
    # Keep the original interval attached to the legacy lift contrast.
    lifts = [t["oracle_lift_ranking"] - t["placebo_lift_ranking"] for t in tasks]
    report["oracle_minus_placebo_lift_ranking"] = fmean(lifts)
    report["task_cluster_bootstrap_95_interval"] = task_interval(lifts, resamples, seed)
    return report


def analyze(rows, *, resamples=2000, seed=42):
    seen = set()
    groups = defaultdict(list)
    equal_length = defaultdict(list)
    for row in rows:
        key = (row["task_id"], row["state_id"])
        if any(not isinstance(x, str) or not x.strip() for x in key) or key in seen:
            raise ValueError("invalid or duplicate task/state identifier")
        seen.add(key)
        budgets = (row["oracle_context_tokens"], row["placebo_context_tokens"])
        if any(type(x) is not int or x <= 0 for x in budgets) or budgets[0] != budgets[1]:
            raise ValueError("real and placebo prompt budgets must match")
        for action in ("preferred", "alternative"):
            ids = row["target_ids"][action]
            if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError("expected valid common target IDs")
            if any(len(row[k][action]) != len(ids) for k in ("student", "oracle", "placebo")):
                raise ValueError("log-prob lengths do not match pinned action targets")
        if row["target_ids"]["preferred"] == row["target_ids"]["alternative"]:
            raise ValueError("candidate actions must differ")
        metrics = state_metrics(*(gap(row[k]) for k in ("student", "oracle", "placebo")))
        groups[key[0]].append(metrics)
        if len(row["target_ids"]["preferred"]) == len(row["target_ids"]["alternative"]):
            equal_length[key[0]].append(metrics)
    if not groups or resamples < 1:
        raise ValueError("expected at least one task and one bootstrap draw")
    report = summarize(groups, resamples, seed)
    report["equal_action_length"] = summarize(equal_length, resamples, seed) if equal_length else None
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with args.input.open() as f:
        report = analyze(json.loads(line) for line in f if line.strip())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
