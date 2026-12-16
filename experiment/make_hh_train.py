#!/usr/bin/env python3
"""Convert Anthropic HH train jsonl.gz into the repo's pt/sft jsonl formats."""
import gzip
import json
import sys

src, pt_path, sft_path = sys.argv[1], sys.argv[2], sys.argv[3]
n = 0
with gzip.open(src, "rt", encoding="utf-8") as fin, \
        open(pt_path, "w", encoding="utf-8") as pt, \
        open(sft_path, "w", encoding="utf-8") as sft:
    for line in fin:
        r = json.loads(line)
        c = r["chosen"].strip()
        j = r["rejected"].strip()
        if not c or not j:
            continue
        pt.write(json.dumps({"chosen": c, "rejected": j}, ensure_ascii=False) + "\n")
        turns, buf, role = [], [], None
        for raw in c.split("\n"):
            s = raw.strip()
            if s.startswith("Human:"):
                if role == "assistant" and buf:
                    turns.append({"role": "assistant", "content": " ".join(buf).strip()})
                role, buf = "user", [s[len("Human:"):].strip()]
            elif s.startswith("Assistant:"):
                if role == "user" and buf:
                    turns.append({"role": "user", "content": " ".join(buf).strip()})
                role, buf = "assistant", [s[len("Assistant:"):].strip()]
            elif s:
                buf.append(s)
        if role == "assistant" and buf:
            turns.append({"role": "assistant", "content": " ".join(buf).strip()})
        if turns and turns[-1]["role"] == "assistant":
            sft.write(json.dumps({"messages": turns}, ensure_ascii=False) + "\n")
        n += 1
print("rows", n)
