"""Run the original SFT entrypoint with immutable local model snapshots.

The original repository remains unchanged. Set QWEN25_7B_LOCAL or
OLMO3_7B_LOCAL to an absolute snapshot directory before invoking this module.
Command-line arguments are identical to tuning.run_sft.
"""

from __future__ import annotations

import os
from pathlib import Path

from tuning.config import HF_MODEL_MAP


ENVIRONMENT_OVERRIDES = {
    "qwen2.5-7B": "QWEN25_7B_LOCAL",
    "olmo3-7B": "OLMO3_7B_LOCAL",
}

for model_name, variable in ENVIRONMENT_OVERRIDES.items():
    value = os.environ.get(variable)
    if value:
        snapshot = Path(value).resolve()
        if not snapshot.is_dir() or not (snapshot / "config.json").is_file():
            raise RuntimeError(f"{variable} must point to a complete local snapshot: {snapshot}")
        HF_MODEL_MAP[model_name] = str(snapshot)

from tuning.run_sft import main


if __name__ == "__main__":
    main()
