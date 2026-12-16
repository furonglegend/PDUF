"""Download the pinned HelpSteer3 preference files used by the rebuilt panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "nvidia/HelpSteer3"
REVISION = "f6d145777bcbde96137596340fab89793acd1031"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = root / "data/helpsteer3"
    manifest_path = output / "download_manifest.json"
    if manifest_path.exists():
        raise SystemExit(f"Refusing to overwrite an existing download manifest: {manifest_path}")
    snapshot = Path(snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        cache_dir=root / "hf-cache",
        allow_patterns=["preference/*"],
        max_workers=args.max_workers,
    )).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for split in ("train", "validation"):
        source = snapshot / "preference" / f"{split}.jsonl.gz"
        destination = output / f"preference_{split}.jsonl.gz"
        if not source.is_file():
            raise RuntimeError(f"Pinned dataset file is missing: {source}")
        shutil.copy2(source, destination)
        records.append({
            "split": split,
            "source_snapshot": str(source),
            "path": str(destination),
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
        })
    payload = {
        "schema_version": 1,
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repo_id": REPO_ID,
        "revision": REVISION,
        "files": records,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
