#!/usr/bin/env python3
"""Generate the 1,080 OpsArena scenarios and write them as JSON (CPU only).

The scenario generator uses a stable hash (sha256 of repr), so one scenario id
gives one instance in every process. The held-out set is the last 300 ids
(scenario_0780 to scenario_1079).

Usage:
  python real_capo/scripts/generate_scenarios.py --output scenarios.json
  python real_capo/scripts/generate_scenarios.py --last 300 --output heldout.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from real_capo.core.eval_instrumentation import scenario_fingerprint  # noqa: E402
from real_capo.core.simulator_wrapper import CheckpointableEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", type=int, default=0, help="only the last N scenarios (0 = all)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    env = CheckpointableEnv()
    scs = list(env.scenarios)
    if args.last:
        scs = scs[-args.last:]
    rows = []
    for sc in scs:
        f = sc.faults[0]
        rows.append({
            "scenario_id": sc.scenario_id,
            "architecture_id": sc.architecture_id,
            "difficulty": sc.difficulty.value,
            "fault_type": f.fault_type.value,
            "target_services": list(f.target_services),
            "fingerprint": scenario_fingerprint(env, sc),
        })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=1, sort_keys=True))
    print(f"{len(rows)} scenarios", dict(Counter(r["difficulty"] for r in rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
