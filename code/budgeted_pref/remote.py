"""Render or explicitly execute remote commands; never load a local LLM."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any

from .io_utils import read_json, write_jsonl


def render_remote_commands(config_path: str | Path, output_path: str | Path, execute: bool = False) -> list[dict[str, Any]]:
    config = read_json(config_path)
    host = config["host"]
    workdir = config["workdir"]
    stages = config["commands"]
    records = []
    for stage in ("sft", "dpo", "generate", "judge"):
        if stage not in stages:
            continue
        body = stages[stage]
        remote_shell = f"cd {shlex.quote(workdir)} && {body}"
        argv = ["ssh", host, remote_shell]
        record = {"stage": stage, "argv": argv, "shell_command": shlex.join(argv), "status": "planned"}
        if execute:
            completed = subprocess.run(argv, check=False)
            record["status"] = "completed" if completed.returncode == 0 else "failed"
            record["returncode"] = completed.returncode
            write_jsonl(output_path, records + [record])
            if completed.returncode != 0:
                raise RuntimeError(f"Remote stage {stage} failed with code {completed.returncode}")
        records.append(record)
    write_jsonl(output_path, records)
    return records
