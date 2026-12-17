"""Compare two frozen endpoint JSONL files, never intermediate checkpoints.

Example row, one per (train_seed, task_id, eval_seed) in each file:
{"train_seed":11,"task_id":"csv-1","eval_seed":23,"checkpoint":20,"success":1}
Usage: python scripts/paired_success.py base.jsonl candidate.jsonl --checkpoint 20

Require the same complete grid and binary outcomes. Supply anonymized IDs.
Check reported grid sizes against the preregistration: cells missing from
both inputs cannot always be detected. The exact two-sided sign-flip test
assumes exchangeability within each independent training-seed pair, conditional
on this frozen task suite. It is NOT uncertainty over unseen task families.
"""
import argparse
from collections import Counter
from itertools import product
import json


def index(rows, checkpoint):
    entries = {}
    for row in rows:
        key = row["train_seed"], row["task_id"], row["eval_seed"]
        if (any(type(row[k]) is not int for k in ("train_seed", "eval_seed", "checkpoint", "success"))
                or not isinstance(key[1], str) or not key[1].strip() or row["success"] not in (0, 1)):
            raise ValueError("expected integer seeds, checkpoint, binary success and a task ID")
        if row["checkpoint"] != checkpoint or key in entries:
            raise ValueError("wrong checkpoint or duplicate evaluation")
        entries[key] = row["success"]
    return entries


def compare(baseline, candidate, checkpoint):
    a, b = index(baseline, checkpoint), index(candidate, checkpoint)
    if not a or a.keys() != b.keys():
        raise ValueError("empty or unpaired evaluations")
    seeds, tasks, trials = [sorted(set(column)) for column in zip(*a)]
    n = len(tasks) * len(trials)
    if len(a) != n * len(seeds):
        raise ValueError("incomplete seed/task/evaluation grid")
    per_seed = []
    null = Counter({0: 1})
    for seed in seeds:
        diffs = [b[k] - a[k] for k in product([seed], tasks, trials)]
        d = sum(diffs)
        per_seed.append(dict(train_seed=seed, fixed=diffs.count(1), broken=diffs.count(-1),
                             delta_pp=100 * d / n))
        # Each seed contributes ONE sign, even when its effect is zero.
        prev, null = null, Counter()
        for x, count in prev.items():
            null[x + d] += count
            null[x - d] += count
    delta = sum(b.values()) - sum(a.values())
    tail = sum(v for k, v in null.items() if abs(k) >= abs(delta))
    return dict(checkpoint=checkpoint, train_seeds=len(seeds), tasks=len(tasks), eval_seeds=len(trials),
                paired_rows=len(a), baseline_rate=sum(a.values()) / len(a),
                candidate_rate=sum(b.values()) / len(a), delta_pp=100 * delta / len(a),
                two_sided_seed_flip_p=tail / (2 ** len(seeds)), per_seed=per_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=argparse.FileType("r"))
    parser.add_argument("candidate", type=argparse.FileType("r"))
    parser.add_argument("--checkpoint", type=int, required=True)
    args = parser.parse_args()
    with args.baseline, args.candidate:
        result = compare(map(json.loads, args.baseline), map(json.loads, args.candidate), args.checkpoint)
    print(json.dumps(result, indent=2))
