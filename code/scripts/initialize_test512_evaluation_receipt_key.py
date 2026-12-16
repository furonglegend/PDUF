"""Initialize the independent test512 evaluation-receipt HMAC key.

Run this explicitly before final evaluation. The command prints only public key
metadata, never secret key bytes. It does not read labels or run an experiment.
"""

from __future__ import annotations

import argparse
import json

from budgeted_pref.test512_confirmation import initialize_test512_evaluation_receipt_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/97/fr/human-synthetic-ext")
    args = parser.parse_args()
    result = initialize_test512_evaluation_receipt_key(args.root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
