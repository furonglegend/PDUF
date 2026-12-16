"""Real per-sample vote schema, AB/BA normalization, and validation."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .io_utils import read_jsonl, write_json, write_jsonl

REQUIRED_VOTE_FIELDS = {
    "vote_id", "pair_id", "judge_id", "sample_index", "order",
    "displayed_choice", "canonical_choice", "raw_response", "cost", "cost_unit",
}


def choice_to_canonical(displayed_choice: str, order: str) -> str:
    displayed_choice, order = displayed_choice.upper(), order.upper()
    if displayed_choice not in {"A", "B"} or order not in {"AB", "BA"}:
        raise ValueError("displayed_choice must be A/B and order must be AB/BA")
    if order == "AB":
        return displayed_choice
    return "B" if displayed_choice == "A" else "A"


def parse_raw_choice(raw_response: str) -> str:
    """Parse the original judge's answer without inventing a verdict."""
    try:
        value = json.loads(raw_response)
        if isinstance(value, dict):
            answer = value.get("answer")
            if answer in {"A", "B", "a", "b"}:
                return str(answer).upper()
    except (json.JSONDecodeError, TypeError):
        pass
    matches = re.findall(r'["\']answer["\']\s*:\s*["\']([ABab])["\']', raw_response)
    if len(matches) == 1:
        return matches[0].upper()
    raise ValueError("Raw judge response has no unique A/B answer")


def normalize_vote(row: dict[str, Any]) -> dict[str, Any]:
    missing = REQUIRED_VOTE_FIELDS - set(row)
    if missing:
        raise ValueError(f"Missing vote fields: {sorted(missing)}")
    vote = dict(row)
    vote["vote_id"] = str(vote["vote_id"])
    vote["pair_id"] = str(vote["pair_id"])
    vote["judge_id"] = str(vote["judge_id"])
    vote["order"] = str(vote["order"]).upper()
    vote["displayed_choice"] = str(vote["displayed_choice"]).upper()
    vote["canonical_choice"] = str(vote["canonical_choice"]).upper()
    if not isinstance(vote["sample_index"], int) or isinstance(vote["sample_index"], bool) or vote["sample_index"] < 0:
        raise ValueError("sample_index must be a nonnegative integer")
    derived = choice_to_canonical(vote["displayed_choice"], vote["order"])
    if derived != vote["canonical_choice"]:
        raise ValueError("canonical_choice does not match displayed_choice and order")
    if not isinstance(vote["raw_response"], str) or not vote["raw_response"].strip():
        raise ValueError("raw_response must contain the actual judge output")
    parsed = parse_raw_choice(vote["raw_response"])
    if parsed != vote["displayed_choice"]:
        raise ValueError("displayed_choice does not match raw_response")
    vote["cost"] = float(vote["cost"])
    if not math.isfinite(vote["cost"]) or vote["cost"] <= 0:
        raise ValueError("cost must be finite and positive")
    if not isinstance(vote["cost_unit"], str) or not vote["cost_unit"]:
        raise ValueError("cost_unit must be a nonempty string")
    for field in ("input_tokens", "output_tokens"):
        if field in vote and (not isinstance(vote[field], int) or vote[field] < 0):
            raise ValueError(f"{field} must be a nonnegative integer")
    if "latency_seconds" in vote and (not math.isfinite(float(vote["latency_seconds"])) or float(vote["latency_seconds"]) < 0):
        raise ValueError("latency_seconds must be finite and nonnegative")
    return vote


def load_votes(path: str | Path, pair_ids: set[str] | None = None) -> list[dict[str, Any]]:
    votes = []
    seen_ids: set[str] = set()
    seen_samples: set[tuple[str, str, int]] = set()
    for line_number, row in enumerate(read_jsonl(path), 1):
        try:
            vote = normalize_vote(row)
            if vote["vote_id"] in seen_ids:
                raise ValueError("duplicate vote_id")
            sample_key = (vote["pair_id"], vote["judge_id"], vote["sample_index"])
            if sample_key in seen_samples:
                raise ValueError("duplicate pair/judge/sample_index")
            if pair_ids is not None and vote["pair_id"] not in pair_ids:
                raise ValueError(f"unknown pair_id {vote['pair_id']}")
        except ValueError as exc:
            raise ValueError(f"Invalid vote at {path}:{line_number}: {exc}") from exc
        seen_ids.add(vote["vote_id"])
        seen_samples.add(sample_key)
        votes.append(vote)
    return votes


def vote_balance_report(votes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], Counter] = defaultdict(Counter)
    units = set()
    for vote in votes:
        grouped[(vote["pair_id"], vote["judge_id"])][vote["order"]] += 1
        units.add(vote["cost_unit"])
    groups = [
        {"pair_id": pair, "judge_id": judge, "AB": counts["AB"], "BA": counts["BA"], "balanced": counts["AB"] == counts["BA"]}
        for (pair, judge), counts in sorted(grouped.items())
    ]
    return {
        "vote_count": sum(g["AB"] + g["BA"] for g in groups),
        "group_count": len(groups),
        "all_groups_balanced": all(g["balanced"] for g in groups),
        "cost_units": sorted(units),
        "groups": groups,
    }


def validate_complete_panel(
    votes: list[dict[str, Any]], pair_ids: set[str], judge_ids: set[str]
) -> dict[str, Any]:
    """Require valid votes for every pair/judge, equal AB/BA and equal depth."""
    report = vote_balance_report(votes)
    groups = {(row["pair_id"], row["judge_id"]): row for row in report["groups"]}
    expected = {(pair_id, judge_id) for pair_id in pair_ids for judge_id in judge_ids}
    missing = sorted(expected - set(groups))
    unbalanced = sorted(key for key in expected & set(groups) if not groups[key]["balanced"])
    empty = sorted(key for key in expected & set(groups) if groups[key]["AB"] == 0)
    depths = {groups[key]["AB"] + groups[key]["BA"] for key in expected & set(groups)}
    if missing or unbalanced or empty or len(depths) > 1:
        raise ValueError(
            "Allocation requires a complete, valid, equally deep AB/BA panel; "
            f"missing={missing}, unbalanced={unbalanced}, empty={empty}, depths={sorted(depths)}"
        )
    report.update({"complete_panel": True, "votes_per_pair_judge": next(iter(depths), 0)})
    return report


def validate_vote_file(input_path: str | Path, output_dir: str | Path, require_balanced: bool = True) -> dict[str, Any]:
    votes = load_votes(input_path)
    report = vote_balance_report(votes)
    report["status"] = "passed" if report["all_groups_balanced"] or not require_balanced else "failed"
    output_dir = Path(output_dir)
    write_json(output_dir / "vote_audit.json", report)
    if report["status"] == "passed":
        write_jsonl(output_dir / "votes.jsonl", votes)
    return report


def aggregate_votes(votes: Iterable[dict[str, Any]]) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for vote in votes:
        grouped[(vote["pair_id"], vote["judge_id"])].append(vote["canonical_choice"])
    return {key: sum(choice == "A" for choice in choices) / len(choices) for key, choices in grouped.items()}
