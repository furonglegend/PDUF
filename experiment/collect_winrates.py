#!/usr/bin/env python3
"""Collect win rates and paired comparisons from judge raw JSONL files.

Each raw file is one arm's per-example judge output (idx, trained_won, ...).
Arms share the same 2,048 evaluation prompts, so comparisons are paired by idx.
"""
import argparse
import glob
import json
import math
import os


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return {r["idx"]: r for r in rows}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * (center - half), 100 * (center + half))


def mcnemar_exact(a, b):
    keys = sorted(set(a) & set(b))
    n01 = sum(1 for k in keys if not a[k]["trained_won"] and b[k]["trained_won"])
    n10 = sum(1 for k in keys if a[k]["trained_won"] and not b[k]["trained_won"])
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return n01, n10, min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--pattern", default="*_judge_raw.jsonl")
    ap.add_argument("--baseline", default=None, help="arm name (file stem prefix) for paired tests")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.eval_dir, args.pattern)))
    arms = {}
    for path in files:
        name = os.path.basename(path).replace("_judge_raw.jsonl", "")
        rows = load(path)
        k = sum(1 for r in rows.values() if r["trained_won"])
        n = len(rows)
        lo, hi = wilson(k, n)
        arms[name] = rows
        print(f"{name:55s} {k:5d}/{n:<5d} {100*k/n:6.2f}  [{lo:5.2f},{hi:5.2f}]")

    if args.baseline:
        base = next((v for k, v in arms.items() if k.startswith(args.baseline)), None)
        if base is None:
            raise SystemExit(f"baseline {args.baseline} not found")
        print("\nPaired McNemar vs", args.baseline)
        for name, rows in arms.items():
            if rows is base:
                continue
            n01, n10, p = mcnemar_exact(base, rows)
            diff = 100 * (sum(r["trained_won"] for r in rows.values()) / len(rows)
                           - sum(r["trained_won"] for r in base.values()) / len(base))
            print(f"{name:55s} diff={diff:+6.2f}  n01={n01:4d} n10={n10:4d}  p={p:.4g}")


if __name__ == "__main__":
    main()
