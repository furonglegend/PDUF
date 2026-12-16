"""Compare three evaluation protocols on the same generated responses.

Protocol A scores a trained response against the human chosen response of the
held-out pair, which is the comparison of the upstream study. Protocol B scores
it against the untrained base model, which is the comparison of the tables.
Protocol C scores it against the ninety eight thousand pair synthetic arm, which
is the strongest arm at the reference budget.

Run from the package root with:  python experiment/make_protocol.py
It reads the raw judge files in experiment_results/ and writes
work/experiment/protocol_numbers_20261206.json.
"""
import json
import math
import os

P = "experiment_results/"
OLD = "experiment_results/"

ARMS = {
    "anchor_s42": "anchor9800_synthetic_helpfulness9800",
    "hs769_s42": "hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800",
    "hs769_49k": "hh769_sft_synth49k_synthetic_helpfulness49000",
    "hs576_9800": "hh576_sft_synth9800_synthetic_helpfulness9800",
    "hs692_9800": "hs692_9800_synthetic_helpfulness9800",
    "hs640_16470": "hs640_16470_synthetic_helpfulness1647016470",
    "hs576_24627": "hs576_24627_synthetic_helpfulness2462724627",
    "shedpo9800": "shedpo9800_hh_train98009800",
    "sh9800": "sh9800_hh_train9800",
    "syn98k": "synth98k_baseline_synthetic_helpfulness98000",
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


def main():
    out = {}
    for name, tag in ARMS.items():
        rec = {}
        for proto in ("A", "C", "B"):
            if proto == "B":
                path = P + tag + "_judge_raw.jsonl"
                if not os.path.exists(path):
                    path = OLD + tag + "_judge_raw.jsonl"
            else:
                path = P + "proto" + proto + "_" + tag + "_judge_raw.jsonl"
            if not os.path.exists(path):
                rec[proto] = None
                continue
            X = load(path)
            idx = sorted(X)
            k = sum(X[i]["trained_won"] for i in idx)
            n = len(idx)
            lo, hi = wilson(k, n)
            rec[proto] = {"k": k, "n": n, "wr": k / n,
                          "ci": [lo, hi]}
        out[name] = rec
        cells = []
        for proto in ("A", "B", "C"):
            r = rec.get(proto)
            cells.append("missing" if r is None else f"{r['wr'] * 100:.2f}")
        print(f"{name:14s} A={cells[0]:>8s} B={cells[1]:>8s} C={cells[2]:>8s}")
    dst = "experiment_results/protocol_numbers.json"
    json.dump(out, open(dst, "w"), indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
