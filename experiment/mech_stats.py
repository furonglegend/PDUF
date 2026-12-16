"""Response statistics of the arms, computed from the archived raw judge files.

Run from deliverable/python with:  python experiment/mech_stats.py
Reports the median and mean response length and the pooled distinct-2 ratio
of each arm, the response-side quantities that our method can report without
re-running a model.
"""
import json
import os

R = "experiment_results/"

ARMS = [
    ("98k reference", "synth98k_baseline_synthetic_helpfulness98000_judge_raw.jsonl"),
    ("reference budget, seed 42", "anchor9800_synthetic_helpfulness9800_judge_raw.jsonl"),
    ("cross-stage, 769", "hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800_judge_raw.jsonl"),
    ("cross-stage, 640", "hs640_16470_synthetic_helpfulness1647016470_judge_raw.jsonl"),
    ("human preference, 769", "synth_sft9800_hhtrain_dpo769_hh_train769_judge_raw.jsonl"),
    ("human preference, repeated", "hhrep769_9800_hh_trainrep9997_judge_raw.jsonl"),
    ("human preference, 2,048", "sh2048_hh_train2048_judge_raw.jsonl"),
    ("human preference, 4,096", "sh4096_hh_train4096_judge_raw.jsonl"),
    ("mixed supervised stage", "mixsft_synthetic_helpfulness9800_judge_raw.jsonl"),
    ("mixed preference stage", "mixdpo_mixdpo9800_judge_raw.jsonl"),
    ("human both stages", "hh_sft769_hhdpo769_hh_train769_judge_raw.jsonl"),
    ("human preference, equal steps", "sh9800_hh_train9800_judge_raw.jsonl"),
    ("supervised only, synthetic", "sftonly_synth9800_judge_raw.jsonl"),
    ("supervised only, human", "hh_sft769_only_judge_raw.jsonl"),
]


def stats(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line)["trained_response"] or "")
    lens = sorted(len(r) for r in rows)
    n = len(rows)
    bags = {}
    total = 0
    for r in rows:
        w = r.lower().split()
        for a, b in zip(w, w[1:]):
            bags[(a, b)] = bags.get((a, b), 0) + 1
            total += 1
    return {
        "n": n,
        "median": lens[n // 2],
        "mean": round(sum(lens) / n, 1),
        "distinct2": round(len(bags) / max(total, 1), 4),
    }


def main():
    out = {}
    for name, f in ARMS:
        p = R + f
        if not os.path.exists(p):
            print(f"{name:30s} missing")
            continue
        s = stats(p)
        out[name] = s
        print(f"{name:30s} n={s['n']} median={s['median']:5d} "
              f"mean={s['mean']:7.1f} distinct-2={s['distinct2']:.4f}")
    with open(R + "mech_stats.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("wrote", R + "mech_stats.json")


if __name__ == "__main__":
    main()
