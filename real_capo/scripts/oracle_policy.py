#!/usr/bin/env python3
"""Scripted oracle on the held-out OpsArena scenarios (CPU only, no LLM).

The oracle reads the true fault targets from the scenario. It issues one
DIAGNOSE on the first target, then RESTART on every target.

Easy and Medium faults are not persistent, so RESTART clears them. Hard faults
are persistent cascade faults. No action in the action set clears them, so no
policy resolves a Hard scenario under the default criterion.

--burn-clock adds SCALE actions after the restarts until the clock limit ends the
episode. With --legacy-clock-resolution this is counted as resolved. It shows the
loophole of the criterion of the submitted records. It is not a repair.

Usage:
  python real_capo/scripts/oracle_policy.py --num-scenarios 300 --output oracle.json
  python real_capo/scripts/oracle_policy.py --ids scenario_0780 scenario_1079
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from real_capo.core.simulator_wrapper import CheckpointableEnv  # noqa: E402
from simulator.actions import Action, ActionType  # noqa: E402
from simulator.core import SimulatorConfig  # noqa: E402


def run_one(env, sc, burn_clock, t_max_steps):
    env.reset(sc.scenario_id)
    targets = list(sc.faults[0].target_services)
    plan = [Action(ActionType.DIAGNOSE, targets[0])] + [Action(ActionType.RESTART, t) for t in targets]
    if burn_clock:
        plan += [Action(ActionType.SCALE, targets[0], {"delta": 10})] * t_max_steps
    resolved, done, steps = False, False, 0
    for a in plan[:t_max_steps]:
        _, _, done, info = env.step(a)
        steps += 1
        if done:
            resolved = bool(info["episode_result"].resolved)
            break
    sim = env._env.simulator
    return {"scenario_id": sc.scenario_id, "difficulty": sc.difficulty.value, "resolved": resolved,
            "done": bool(done), "steps": steps, "end_time": float(sim.current_time),
            "injector_faults_at_end": len(sim.fault_injector.active_faults)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-scenarios", type=int, default=300, help="last N scenarios (held-out ids)")
    ap.add_argument("--ids", nargs="*", default=None, help="explicit scenario ids (overrides --num-scenarios)")
    ap.add_argument("--burn-clock", action="store_true")
    ap.add_argument("--legacy-clock-resolution", action="store_true")
    ap.add_argument("--t-max-steps", type=int, default=20)
    ap.add_argument("--output", default="")
    args = ap.parse_args()
    env = CheckpointableEnv(config=SimulatorConfig(
        random_seed=0, strict_resolution=True, gate_time_bonus_on_diagnose=True,
        min_active_actions_for_resolved=1, legacy_clock_resolution=args.legacy_clock_resolution))
    by_id = {s.scenario_id: s for s in env.scenarios}
    scs = [by_id[i] for i in args.ids] if args.ids else list(env.scenarios)[-args.num_scenarios:]
    recs = [run_one(env, sc, args.burn_clock, args.t_max_steps) for sc in scs]
    tab = defaultdict(lambda: [0, 0])
    for r in recs:
        tab[r["difficulty"]][0] += r["resolved"]
        tab[r["difficulty"]][1] += 1
    summary = {d: f"{a}/{b}" for d, (a, b) in sorted(tab.items())}
    out = {"flags": {"burn_clock": args.burn_clock, "legacy_clock_resolution": args.legacy_clock_resolution,
                     "t_max_steps": args.t_max_steps},
           "summary": summary, "records": recs}
    print(json.dumps({"flags": out["flags"], "summary": summary}))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
