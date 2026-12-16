"""Budget-line contrasts and the same-purchase stage contrast.

Both are paired exact McNemar comparisons on the stored judge outputs, so the
budget table of our method and its same-purchases stage contrast can be recomputed
without a GPU.  Run from the repository root:

    python experiment/budget_contrasts.py
"""
import json
import os
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiment_results")

# arm name -> raw judge file of the arm, all against the 98k reference
BUDGET = {
    "hs384_49k": "hh384_sft_synth49k_synthetic_helpfulness49000_judge_raw.jsonl",
    "hs640_16470": "hs640_16470_synthetic_helpfulness1647016470_judge_raw.jsonl",
    "hs692_9800": "hs692_9800_synthetic_helpfulness9800_judge_raw.jsonl",
    "hs576_24627": "hs576_24627_synthetic_helpfulness2462724627_judge_raw.jsonl",
    "hs769_49k": "hh769_sft_synth49k_synthetic_helpfulness49000_judge_raw.jsonl",
    "hs769_s42": "hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800_judge_raw.jsonl",
}
REF98 = "synth98k_baseline_synthetic_helpfulness98000_judge_raw.jsonl"

# the same purchases at the two stages
STAGE = ("hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800_judge_raw.jsonl",
         "synth_sft9800_hhtrain_dpo769_hh_train769_judge_raw.jsonl")


def load(name):
    out = {}
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out[rec["idx"]] = bool(rec["trained_won"])
    return out


def mcnemar(x, y):
    n01 = sum(1 for i in x if x[i] and not y[i])
    n10 = sum(1 for i in x if not x[i] and y[i])
    n = n01 + n10
    k = min(n01, n10)
    p = min(1.0, 2.0 * sum(comb(n, j) for j in range(k + 1)) / 2.0 ** n) if n else 1.0
    diff = 100.0 * sum(x[i] - y[i] for i in x) / len(x)
    return {"n01": n01, "n10": n10, "diff_pp": diff, "p": p}


def main():
    ref = load(REF98)
    out = {"reference_98k": 100.0 * sum(ref.values()) / len(ref), "vs_98k": {}}
    for arm, f in BUDGET.items():
        out["vs_98k"][arm] = mcnemar(load(f), ref)
    x, y = load(STAGE[0]), load(STAGE[1])
    out["stage_same_purchases"] = {"HS_vs_SH": mcnemar(x, y)}
    path = os.path.join(RES, "budget_contrasts.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
