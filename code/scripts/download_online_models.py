"""Download the pinned online-judge snapshots without loading them on GPUs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download


MODELS = (
    ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir).resolve()
    manifest_path = Path(args.manifest).resolve()
    if manifest_path.exists():
        raise SystemExit(f"Refusing to overwrite an existing download manifest: {manifest_path}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for repo_id, revision in MODELS:
        print(f"Downloading {repo_id} at {revision}", flush=True)
        snapshot = Path(snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            max_workers=args.max_workers,
        )).resolve()
        if snapshot.name != revision or not (snapshot / "config.json").is_file():
            raise RuntimeError(f"Downloaded snapshot does not match the pinned revision: {snapshot}")
        records.append({
            "repo_id": repo_id,
            "revision": revision,
            "snapshot_path": str(snapshot),
            "status": "completed",
        })
        print(f"Completed {repo_id}: {snapshot}", flush=True)
    payload = {
        "schema_version": 1,
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
