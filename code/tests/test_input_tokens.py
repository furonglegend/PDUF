import tempfile
import unittest
from pathlib import Path

from budgeted_pref.input_tokens import generate_input_token_metadata
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl


class FakeTokenizer:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return list(range(10 if self.model == "Qwen/Qwen3-8B" else 12))


class InputTokenMetadataTests(unittest.TestCase):
    def test_pinned_generation_needs_no_votes_and_optional_consistency_check(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pairs = root / "pairs.jsonl"
            write_jsonl(pairs, [{
                "pair_id": "p1", "prompt": [{"role": "user", "content": "question"}],
                "response_a": "a", "response_b": "b",
            }])
            config = root / "collection_config.json"
            write_json(config, {
                "task": "helpfulness", "pairs_path": str(pairs),
                "chat_template_kwargs": {"enable_thinking": False},
                "judges": {
                    "cheap": {"model": "Qwen/Qwen3-8B", "revision": "a" * 40},
                    "strong": {"model": "Qwen/Qwen3-32B", "revision": "b" * 40},
                },
                "votes_path": str(root / "nonexistent-votes.jsonl"),
            })
            tokenizers = []
            factory_calls = []

            def factory(model, revision):
                factory_calls.append((model, revision))
                tokenizer = FakeTokenizer(model)
                tokenizers.append(tokenizer)
                return tokenizer

            output = root / "input_tokens.jsonl"
            manifest_path = root / "input_tokens_manifest.json"
            manifest = generate_input_token_metadata(
                config, output, manifest_path, tokenizer_factory=factory,
            )
            rows = list(read_jsonl(output))
            self.assertEqual(len(rows), 4)
            self.assertEqual({(row["judge_id"], row["order"]) for row in rows}, {
                (judge, order) for judge in ("cheap", "strong") for order in ("AB", "BA")
            })
            self.assertEqual(factory_calls, [
                ("Qwen/Qwen3-8B", "a" * 40),
                ("Qwen/Qwen3-32B", "b" * 40),
            ])
            for tokenizer in tokenizers:
                self.assertEqual(len(tokenizer.calls), 2)
                for _, kwargs in tokenizer.calls:
                    self.assertEqual(kwargs, {
                        "tokenize": True, "add_generation_prompt": True,
                        "enable_thinking": False,
                    })
            self.assertEqual(manifest["pairs_sha256"], sha256_file(pairs))
            self.assertEqual(manifest["output_sha256"], sha256_file(output))
            self.assertFalse(manifest["vote_bank_required"])
            self.assertFalse(manifest["consistency_check"]["performed"])
            self.assertEqual(read_json(manifest_path), manifest)

            votes = root / "votes.jsonl"
            write_jsonl(votes, [{
                "pair_id": "p1", "judge_id": "cheap", "order": "AB", "input_tokens": 10,
            }])
            checked = generate_input_token_metadata(
                config, root / "checked.jsonl", tokenizer_factory=factory, votes_path=votes,
            )
            self.assertEqual(checked["consistency_check"]["checked_vote_count"], 1)
            write_jsonl(votes, [{
                "pair_id": "p1", "judge_id": "cheap", "order": "AB", "input_tokens": 11,
            }])
            with self.assertRaisesRegex(ValueError, "do not match"):
                generate_input_token_metadata(
                    config, root / "mismatch.jsonl", tokenizer_factory=factory, votes_path=votes,
                )


if __name__ == "__main__":
    unittest.main()
