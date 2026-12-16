#!/usr/bin/env bash
# CPU-only engineering preflight. Run on the server after copying this directory.
set -euo pipefail

cd "$(dirname "$0")/.."
python -m unittest discover -s tests -v
python -m budgeted_pref matrix configs/matrix.micro.json --output artifacts/matrix_micro

# The following require real data and server-specific configs. Copy the matching
# example JSON, set immutable revisions/absolute paths, then uncomment one by one.
# python -m budgeted_pref audit-data configs/data_audit.server.json
# python -m budgeted_pref validate-votes configs/votes.server.json
# python -m budgeted_pref fit-calibrator configs/calibration.server.json
# python -m budgeted_pref allocate configs/allocation.server.json

# Do not run large-model commands from this preflight. After data/vote audits,
# configure remote.server.json with actual server entrypoints and first inspect:
# python -m budgeted_pref remote-plan configs/remote.server.json --output artifacts/remote_plan.jsonl
