"""Tiny one-process GPU probe; imported by the preflight CLI only at runtime.

No CUDA/torch import happens until ``main`` is called. The parent launcher sets
exactly one physical device in CUDA_VISIBLE_DEVICES and records this process's
health, timeout, or failure without contacting any other card.
"""

from __future__ import annotations

import json
import os
import sys


def main() -> int:
    physical = os.environ.get("PYJL_GPU_PROBE_PHYSICAL_DEVICE", "")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        if not physical.isdigit() or int(physical) == 0 or visible != physical:
            raise RuntimeError("Probe requires exactly one nonzero, matching physical GPU")
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one CUDA device must be available inside the probe")
        values = torch.ones(8, dtype=torch.float32, device="cuda")
        result = float((values * 2).sum().item())
        torch.cuda.synchronize()
        if result != 16.0:
            raise RuntimeError(f"Unexpected CUDA arithmetic result: {result}")
        payload = {
            "status": "healthy",
            "physical_device": int(physical),
            "device_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
        }
        print(json.dumps(payload, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "failed", "physical_device": int(physical) if physical.isdigit() else None,
            "error": f"{type(exc).__name__}: {exc}",
        }), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
