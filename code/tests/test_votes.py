import json
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.io_utils import write_jsonl
from budgeted_pref.votes import choice_to_canonical, load_votes, normalize_vote, validate_vote_file, vote_balance_report


def vote(order="AB", displayed="A", sample=0, judge="cheap"):
    return {
        "vote_id": f"p:{judge}:{sample}:{order}", "pair_id": "p", "judge_id": judge,
        "sample_index": sample, "order": order, "displayed_choice": displayed,
        "canonical_choice": choice_to_canonical(displayed, order),
        "raw_response": json.dumps({"answer": displayed, "reasoning": "actual raw output"}),
        "input_tokens": 20, "output_tokens": 5, "cost": 0.01, "cost_unit": "gpu_hour",
    }


class VoteTests(unittest.TestCase):
    def test_order_reversal(self):
        self.assertEqual(choice_to_canonical("A", "BA"), "B")
        self.assertEqual(normalize_vote(vote("BA", "A"))["canonical_choice"], "B")

    def test_raw_output_mismatch_rejected(self):
        row = vote()
        row["displayed_choice"] = "B"
        row["canonical_choice"] = "B"
        with self.assertRaisesRegex(ValueError, "raw_response"):
            normalize_vote(row)

    def test_duplicate_sample_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "votes.jsonl"
            second = vote()
            second["vote_id"] = "different-vote-id"
            write_jsonl(path, [vote(), second])
            with self.assertRaisesRegex(ValueError, "duplicate pair/judge"): 
                load_votes(path)

    def test_balance_report_and_file_validation(self):
        rows = [vote("AB", "A", 0), vote("BA", "B", 1)]
        report = vote_balance_report(rows)
        self.assertTrue(report["all_groups_balanced"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "votes.jsonl"
            write_jsonl(path, rows)
            result = validate_vote_file(path, Path(tmp) / "out")
            self.assertEqual(result["status"], "passed")

    def test_unbalanced_panel_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "votes.jsonl"
            write_jsonl(path, [vote("AB", "A", 0)])
            result = validate_vote_file(path, Path(tmp) / "out")
            self.assertEqual(result["status"], "failed")
            self.assertFalse((Path(tmp) / "out/votes.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
