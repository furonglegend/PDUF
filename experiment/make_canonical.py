"""Recompute the canonical numbers of the campaign from raw judge outputs.

Run from E:/pyproject/pyjl with:  python work/experiment/make_canonical.py
It writes work/experiment/canonical_numbers_20261206.json and prints a table.
Every contrast is a paired exact McNemar test against the stated reference arm.
"""
import json
import math
import statistics as st

B = "experiment_results/"
P = "experiment_results/"

ARMS = {
    "anchor_s42": (B + "anchor9800_synthetic_helpfulness9800_judge_raw.jsonl", None),
    "anchor_s13": (P + "anchor9800_s13_synthetic_helpfulness139800_judge_raw.jsonl", None),
    "anchor_s7": (P + "anchor9800_s7_synthetic_helpfulness79800_judge_raw.jsonl", None),
    "hs769_s42": (B + "hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800_judge_raw.jsonl", ["anchor_s42", "syn98k"]),
    "hs769_s13": (P + "hhtrain_s13_judge_raw.jsonl", "anchor_s13"),
    "hs769_s7": (P + "hhtrain_s7_synthetic_helpfulness79800_judge_raw.jsonl", "anchor_s7"),
    "sh_hh769": (B + "synth_sft9800_hhtrain_dpo769_hh_train769_judge_raw.jsonl", "anchor_s42"),
    "sh_hs3769": (B + "synth_sft9800_hs3_dpo769_helpsteer3769_judge_raw.jsonl", "anchor_s42"),
    "hh769": (B + "hh_sft769_hhdpo769_hh_train769_judge_raw.jsonl", "anchor_s42"),
    "s_only": (B + "sftonly_synth9800_judge_raw.jsonl", "anchor_s42"),
    "h_only": (B + "hh_sft769_only_judge_raw.jsonl", None),
    "hs384_9800": (P + "hh384_sft_synth9800_synthetic_helpfulness9800_judge_raw.jsonl", "anchor_s42"),
    "hs576_9800": (P + "hh576_sft_synth9800_synthetic_helpfulness9800_judge_raw.jsonl", "anchor_s42"),
    "hs384_49k": (P + "hh384_sft_synth49k_synthetic_helpfulness49000_judge_raw.jsonl", "anchor_s42"),
    "hs769_49k": (P + "hh769_sft_synth49k_synthetic_helpfulness49000_judge_raw.jsonl", ["anchor_s42", "syn98k", "hs769_s42"]),
    "hh1536_9800": (P + "hh1536_sft_synth9800_synthetic_helpfulness9800_judge_raw.jsonl", "anchor_s42"),
    "hs3sft769_9800": (P + "hs3_sft769_synth9800_synthetic_helpfulness9800_judge_raw.jsonl", "anchor_s42"),
    "syn98k": (P + "synth98k_baseline_synthetic_helpfulness98000_judge_raw.jsonl", "anchor_s42"),
    "hs692_9800": (P + "hs692_9800_synthetic_helpfulness9800_judge_raw.jsonl", ["anchor_s42", "syn98k", "hs576_9800", "hs769_s42"]),
    "hs640_16470": (P + "hs640_16470_synthetic_helpfulness1647016470_judge_raw.jsonl", ["anchor_s42", "syn98k", "hs769_s42", "hs769_49k"]),
    "hs576_24627": (P + "hs576_24627_synthetic_helpfulness2462724627_judge_raw.jsonl", ["anchor_s42", "syn98k", "hs576_9800"]),
    "shedpo9800": (P + "shedpo9800_hh_train98009800_judge_raw.jsonl", ["anchor_s42", "hs769_s42"]),
    "sh9800": (P + "sh9800_hh_train9800_judge_raw.jsonl", ["anchor_s42", "hs769_s42"]),
    "s640_16470_s13": (P + "hs640_16470_s13_synthetic_helpfulness1647016470_judge_raw.jsonl", ["anchor_s13", "syn98k"]),
    "s640_16470_s7": (P + "hs640_16470_s7_synthetic_helpfulness1647016470_judge_raw.jsonl", ["anchor_s7", "syn98k"]),
    "s576_24627_s13": (P + "hs576_24627_s13_synthetic_helpfulness2462724627_judge_raw.jsonl", ["anchor_s13", "syn98k"]),
    "hhrep769_9800": (P + "hhrep769_9800_hh_trainrep9997_judge_raw.jsonl", ["anchor_s42", "hs769_s42"]),
    "sh2048_9800": (P + "sh2048_hh_train2048_judge_raw.jsonl", ["anchor_s42", "hs769_s42"]),
    "sh4096_9800": (P + "sh4096_hh_train4096_judge_raw.jsonl", ["anchor_s42", "hs769_s42"]),
    "mixsft": (P + "mixsft_synthetic_helpfulness9800_judge_raw.jsonl", ["anchor_s42", "hs769_s42"]),
    "mixdpo": (P + "mixdpo_mixdpo9800_judge_raw.jsonl", ["anchor_s42", "hs769_s42"]),
}


def load(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        rows[d["idx"]] = d
    return rows


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(X, Y, idx):
    n01 = sum(1 for i in idx if not X[i]["trained_won"] and Y[i]["trained_won"])
    n10 = sum(1 for i in idx if X[i]["trained_won"] and not Y[i]["trained_won"])
    N = n01 + n10
    tail = 2 * sum(math.comb(N, x) for x in range(min(n01, n10) + 1)) / 2 ** N if N else 1.0
    p = min(1.0, tail)
    return n01, n10, p


def main():
    import os
    data = {}
    ref = load(ARMS["anchor_s42"][0])
    idx = sorted(ref)
    for name, (path, refname) in ARMS.items():
        if not os.path.exists(path):
            print(f"{name:16s} missing raw file")
            continue
        X = load(path)
        k = sum(X[i]["trained_won"] for i in idx)
        n = len(idx)
        lo, hi = wilson(k, n)
        med = st.median([len(X[i]["trained_response"]) for i in idx])
        rec = {"k": k, "n": n, "wr": k / n, "ci": [lo, hi], "medlen": med}
        refs = [refname] if isinstance(refname, str) else (refname or [])
        for rn in refs:
            if not os.path.exists(ARMS[rn][0]):
                continue
            R = load(ARMS[rn][0])
            n01, n10, p = mcnemar(R, X, idx)
            rec.setdefault("vs", {})[rn] = {
                "n01": n01, "n10": n10, "p": p,
                "diff_pp": (k - sum(R[i]["trained_won"] for i in idx)) / n * 100}
        data[name] = rec
        line = f"{name:16s} {k}/{n} = {k / n * 100:.2f}% CI[{lo * 100:.2f},{hi * 100:.2f}] med={med:.0f}"
        if "vs" in rec:
            v = list(rec["vs"].values())[0]
            line += f"  vs {list(rec['vs'])[0]}: {v['diff_pp']:+.2f} pp n01={v['n01']} n10={v['n10']} p={v['p']:.3g}"
        print(line)
    out = "experiment_results/canonical_numbers.json"
    json.dump(data, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
