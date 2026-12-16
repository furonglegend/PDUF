"""Split-half selection replay, equivalence tests, length-stratified comparison.

Inputs are the raw judge files in deliverable/python/experiment_results.
Output is experiment_results/split_equiv_numbers.json.
"""
import json
import math
import os
import random

from scipy.stats import binom, chi2, norm

ROOT = "experiment_results"
ARMS = {
    "98k": "synth98k_baseline_synthetic_helpfulness98000_judge_raw.jsonl",
    "640_16470": "hs640_16470_synthetic_helpfulness1647016470_judge_raw.jsonl",
    "692_9800": "hs692_9800_synthetic_helpfulness9800_judge_raw.jsonl",
    "576_24627": "hs576_24627_synthetic_helpfulness2462724627_judge_raw.jsonl",
    "384_49k": "hh384_sft_synth49k_synthetic_helpfulness49000_judge_raw.jsonl",
    "769_9800": "hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800_judge_raw.jsonl",
}


def load(name):
    rows = {}
    path = os.path.join(ROOT, name)
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            rows[rec["idx"]] = rec
    return rows


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2.0 * n)
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (p, (c - h) / d, (c + h) / d)


def mcnemar_exact(n01, n10):
    m = n01 + n10
    if m == 0:
        return 1.0
    k = min(n01, n10)
    p = 2.0 * binom.cdf(k, m, 0.5)
    return min(1.0, p)


def paired(rows_a, rows_b, keep=None):
    n01 = n10 = 0
    idx = sorted(set(rows_a) & set(rows_b))
    if keep is not None:
        idx = [i for i in idx if i in keep]
    for i in idx:
        a = 1 if rows_a[i]["trained_won"] else 0
        b = 1 if rows_b[i]["trained_won"] else 0
        if a == 1 and b == 0:
            n10 += 1
        elif a == 0 and b == 1:
            n01 += 1
    n = len(idx)
    diff = (n10 - n01) / n
    var = ((n01 + n10) - (n10 - n01) ** 2 / n) / (n * n)
    se = math.sqrt(max(var, 1e-12))
    return {"n": n, "n01": n01, "n10": n10, "diff_pp": 100 * diff,
            "se_pp": 100 * se, "p": mcnemar_exact(n01, n10)}


def tost(res, margin_pp):
    diff = res["diff_pp"] / 100.0
    se = res["se_pp"] / 100.0
    d = margin_pp / 100.0
    z1 = (diff + d) / se
    z2 = (d - diff) / se
    p1 = 1.0 - norm.cdf(z1)
    p2 = 1.0 - norm.cdf(z2)
    return {"margin_pp": margin_pp, "p_tost": max(p1, p2), "z_low": z1, "z_high": z2}


def length_stats(rows):
    return {i: len(r["trained_response"] or "") for i, r in rows.items()}


def cmh(strata):
    """strata: list of (n01, n10) discordant counts per stratum."""
    num = 0.0
    den = 0.0
    for b, c in strata:
        m = b + c
        if m == 0:
            continue
        num += (b - m / 2.0)
        den += m / 4.0
    if den <= 0:
        return {"cmh_z": 0.0, "cmh_p": 1.0}
    z = num / math.sqrt(den)
    return {"cmh_z": z, "cmh_p": 2.0 * (1.0 - norm.cdf(abs(z)))}


def main():
    rows = {k: load(v) for k, v in ARMS.items()}
    out = {}

    idx = sorted(set.intersection(*[set(r) for r in rows.values()]))
    print("common idx", len(idx))
    perm = list(idx)
    random.Random(20261207).shuffle(perm)
    half = len(perm) // 2
    S = set(perm[:half])
    T = set(perm[half:])
    out["split"] = {"n_S": len(S), "n_T": len(T), "seed": 20261207}

    cand = ["640_16470", "692_9800", "576_24627", "384_49k", "98k"]
    sel = {}
    for arm in cand:
        a = rows[arm]
        n = len(idx)
        k = sum(1 for i in idx if a[i]["trained_won"])
        p, lo, hi = wilson(k, n)
        sel[arm] = {"full": {"wr": 100 * p, "lo": 100 * lo, "hi": 100 * hi},
                    "S": {"wr": 100 * sum(1 for i in S if a[i]["trained_won"]) / len(S)},
                    "T": {"wr": 100 * sum(1 for i in T if a[i]["trained_won"]) / len(T)}}
    out["arms"] = sel

    best_S = max(cand, key=lambda a: sel[a]["S"]["wr"])
    out["selected_on_S"] = best_S
    out["selection"] = {}
    for arm in cand:
        if arm == "98k":
            continue
        full = paired(rows[arm], rows["98k"])
        onT = paired(rows[arm], rows["98k"], keep=T)
        onS = paired(rows[arm], rows["98k"], keep=S)
        out["selection"][arm] = {"full": full, "S": onS, "T": onT,
                                 "tost_full": {str(m): tost(full, m) for m in (1.0, 1.5, 2.0)}}

    # Length-stratified 640 vs 98k.
    la = length_stats(rows["640_16470"])
    lb = length_stats(rows["98k"])
    common = [i for i in idx]
    avg = {i: (la[i] + lb[i]) / 2.0 for i in common}
    order = sorted(common, key=lambda i: avg[i])
    q = len(order) // 4
    strata = [set(order[0:q]), set(order[q:2 * q]), set(order[2 * q:3 * q]), set(order[3 * q:])]

    def stratify(label):
        res = []
        for s in strata:
            on = paired(rows["640_16470"], rows["98k"], keep=s)
            res.append({"n": on["n"], "n01": on["n01"], "n10": on["n10"],
                        "diff_pp": on["diff_pp"]})
        cm = cmh([(r["n10"], r["n01"]) for r in res])
        return {"by": label, "strata": res, "cmh": cm}

    out["length_640_vs_98k"] = stratify("average_length")
    order2 = sorted(common, key=lambda i: la[i])
    q = len(order2) // 4
    strata = [set(order2[0:q]), set(order2[q:2 * q]), set(order2[2 * q:3 * q]), set(order2[3 * q:])]
    out["length_640_by_own"] = stratify("own_length")

    with open("experiment_results/split_equiv_numbers.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["selection"]["640_16470"]["T"], indent=1))
    print("selected on S:", best_S)
    print(json.dumps({k: v["T"]["wr"] for k, v in sel.items()}, indent=1))
    print(json.dumps(out["length_640_vs_98k"]["cmh"], indent=1))
    print(json.dumps(out["length_640_vs_98k"]["strata"], indent=1))
    for arm in ("692_9800", "576_24627"):
        print(arm, json.dumps(out["selection"][arm]["full"], indent=1))
        print(arm, json.dumps(out["selection"][arm]["tost_full"], indent=1))


if __name__ == "__main__":
    main()
