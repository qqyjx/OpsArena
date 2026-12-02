"""Opt-in eval instrumentation for the paired-seeds re-evaluation (PREREG_PAIRED_SEEDS).

Scenario fingerprints and episode detail for eval_baseline.py.

  scenario fingerprint  the scenario generator seeds the target draw with a
      stable hash (sha256 of repr, first 8 bytes), so a scenario id gives the
      same instance in every process. The fingerprint is a hash of the whole
      scenario; compare it across runs to check that.

  episode detail (--log-episode-detail)  per-record actions, end clock, faults left in the injector,
      end reason, and a scenario fingerprint.

CPU-only fingerprint dump (used for the cross-machine check):
  python -m real_capo.core.eval_instrumentation --fingerprints [--num 300]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))


def stable_hash(s: Any) -> int:
    """The hash the scenario generator uses: sha256(repr(s))[:8], big-endian, unsigned."""
    from simulator.faults import stable_hash as _h
    return _h(s)


def faults_module():
    """The module object whose FaultScenarioGenerator the simulator uses."""
    from simulator.faults import FaultScenarioGenerator
    return sys.modules[FaultScenarioGenerator.__module__]


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))


def scenario_fingerprint(env, sc) -> str:
    """sha256 of a canonical JSON: architecture (id and ordered service ids), difficulty, scenario id,
    and every fault (id, type, severity, ordered targets, persistent, duration, parameters)."""
    tmpl = env._env.template_library.get_template(sc.architecture_id)
    doc = {
        "scenario_id": sc.scenario_id,
        "architecture_id": sc.architecture_id,
        "architecture_services": list(tmpl.get_service_ids()) if tmpl is not None else None,
        "difficulty": getattr(sc.difficulty, "value", str(sc.difficulty)),
        "faults": [
            {
                "fault_id": f.fault_id,
                "fault_type": getattr(f.fault_type, "value", str(f.fault_type)),
                "severity": getattr(f.severity, "value", str(f.severity)),
                "target_services": list(f.target_services),
                "persistent": bool(f.persistent),
                "duration": f.duration,
                "parameters": _jsonable(f.parameters),
            }
            for f in sc.faults
        ],
    }
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def action_entry(t: int, action) -> Dict[str, Any]:
    return {
        "t": int(t),
        "type": action.action_type.value,
        "service": action.service_id,
        "params": _jsonable(action.parameters),
    }


def end_reason(sim, done: bool) -> str:
    """Why the episode ended. Same order as Simulator._check_done; 'eval_step_cap' when the eval loop ran out."""
    if not done:
        return "eval_step_cap"
    if sim.current_step >= sim.config.max_steps:
        return "max_steps"
    if sim.current_time >= sim.config.max_time:
        return "max_time"
    if sim._is_system_healthy() and len(sim.fault_injector.active_faults) == 0:
        return "healthy_no_fault"
    return "unknown"


def episode_detail(env, sc, actions: List[Dict[str, Any]], done: bool) -> Dict[str, Any]:
    sim = env._env.simulator
    return {
        "actions": actions,
        "end_time": float(sim.current_time),
        "injector_faults_at_end": sorted(sim.fault_injector.active_faults.keys()),
        "done_reason": end_reason(sim, done),
        "scenario_fingerprint": scenario_fingerprint(env, sc),
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--fingerprints", action="store_true", required=True)
    ap.add_argument("--num", type=int, default=300, help="last N scenarios (eval held-out set)")
    args = ap.parse_args()
    from simulator.core import SimulatorConfig
    from real_capo.core.simulator_wrapper import CheckpointableEnv

    env = CheckpointableEnv(config=SimulatorConfig(random_seed=0))
    out = {
        "python": sys.version.split()[0],
        "faults_file": faults_module().__file__,
        "fingerprints": {sc.scenario_id: scenario_fingerprint(env, sc) for sc in env.scenarios[-args.num:]},
    }
    print(json.dumps(out, sort_keys=True, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
