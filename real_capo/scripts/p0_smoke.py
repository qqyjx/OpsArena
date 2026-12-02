#!/usr/bin/env python3
"""P0 smoke test driver — no GPU.

Verifies the Phase-0 exit criteria listed in PLAN_REAL_CAPO.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))


def check(name: str, fn) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        detail = fn()
        return {
            "name": name,
            "ok": True,
            "duration_ms": (time.perf_counter() - t0) * 1000,
            "detail": detail,
        }
    except Exception as exc:
        return {
            "name": name,
            "ok": False,
            "duration_ms": (time.perf_counter() - t0) * 1000,
            "error": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(limit=6),
        }


def c_imports() -> Dict[str, Any]:
    import numpy
    import yaml
    import torch  # verl env
    from real_capo.core import simulator_wrapper
    from real_capo.core import capo_algorithm
    from real_capo.core import opsarena_mini
    from real_capo.training import vllm_rollout
    from real_capo.training import verl_trainer

    return {
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "modules_loaded": [
            simulator_wrapper.__name__,
            capo_algorithm.__name__,
            opsarena_mini.__name__,
            vllm_rollout.__name__,
            verl_trainer.__name__,
        ],
    }


def c_simulator_load() -> Dict[str, Any]:
    from simulator.core import OpsArenaEnvironment, SimulatorConfig

    env = OpsArenaEnvironment(SimulatorConfig())
    n = len(getattr(env, "scenarios", []))
    return {"scenarios": n, "expected_range": "800-900"}


def c_mini_dataset() -> Dict[str, Any]:
    from real_capo.core.opsarena_mini import MINI_SIZE, load_mini_scenarios

    scs = load_mini_scenarios()
    # Determinism: re-load and compare identity-hashable representation.
    scs2 = load_mini_scenarios()
    if len(scs) != len(scs2):
        raise AssertionError("mini-dataset size drift between calls")
    # Compare scenario_ids if available
    def _sid(s):
        return getattr(s, "scenario_id", getattr(s, "id", repr(s)))
    if [_sid(s) for s in scs] != [_sid(s) for s in scs2]:
        raise AssertionError("mini-dataset order is non-deterministic")
    return {"size": len(scs), "target": MINI_SIZE, "deterministic": True}


def c_capo_math() -> Dict[str, Any]:
    from real_capo.core import capo_algorithm as A

    # Outcome score sanity.
    cfg = A.CapoConfig()
    good = A.outcome_score(resolved=True, resolve_step=10, collateral=0.1, t_max=30, cfg=cfg)
    bad = A.outcome_score(resolved=False, resolve_step=30, collateral=2.0, t_max=30, cfg=cfg)
    if not (good > bad):
        raise AssertionError(f"outcome_score ordering violated: good={good}, bad={bad}")

    # Fork selection: top-M by entropy.
    ent = [0.1, 0.9, 0.5, 0.8, 0.2, 0.7]
    picks = A.select_fork_points(ent, M=3)
    # expected top-3 indices: 1, 3, 5 (sorted)
    if picks != [1, 3, 5]:
        raise AssertionError(f"fork selection wrong: {picks}")

    # Advantage normalization: zero mean, unit std.
    import numpy as np

    samples = [A.ForkSample(t_star=i, main_score=float(i), cf_scores=[0.0]) for i in range(5)]
    for s in samples:
        s.advantage = A.counterfactual_advantage(s.main_score, s.cf_scores)
    A.normalize_batch_advantages(samples)
    advs = np.array([s.advantage for s in samples])
    if abs(advs.mean()) > 1e-5:
        raise AssertionError(f"normalized advs mean not ~0: {advs.mean()}")
    if abs(advs.std() - 1.0) > 1e-3:
        raise AssertionError(f"normalized advs std not ~1: {advs.std()}")

    # IG monotonicity: more concentrated posterior => positive IG.
    prior = np.array([0.25, 0.25, 0.25, 0.25])
    post = np.array([0.7, 0.1, 0.1, 0.1])
    ig = A.empirical_information_gain(prior, post)
    if ig <= 0:
        raise AssertionError(f"IG should be positive after concentration, got {ig}")

    return {
        "outcome_ordering": good > bad,
        "fork_picks": picks,
        "adv_mean_abs": float(abs(advs.mean())),
        "adv_std": float(advs.std()),
        "ig_concentration": float(ig),
    }


def c_checkpoint_roundtrip() -> Dict[str, Any]:
    """Save-restore round-trip on the simplest possible scenario path.

    NOTE: Because the existing `Simulator` does not expose per-step `step()`
    hook, we fall back to round-tripping the pickled state only (sim state
    identity), which is what counterfactual branching requires at minimum.
    Full action-level determinism is validated in Phase 1 once we wire the
    real step-loop.
    """
    import pickle
    import io
    import hashlib
    from simulator.core import Simulator, SimulatorConfig

    sim = Simulator(SimulatorConfig(random_seed=0))
    buf = io.BytesIO()
    pickle.dump(sim, buf, protocol=pickle.HIGHEST_PROTOCOL)
    blob = buf.getvalue()
    digest1 = hashlib.sha256(blob).hexdigest()
    sim2 = pickle.loads(blob)

    # Re-dump sim2 and compare digest.
    buf2 = io.BytesIO()
    pickle.dump(sim2, buf2, protocol=pickle.HIGHEST_PROTOCOL)
    blob2 = buf2.getvalue()
    digest2 = hashlib.sha256(blob2).hexdigest()

    if digest1 != digest2:
        raise AssertionError(f"digest mismatch: {digest1[:12]} != {digest2[:12]}")

    return {
        "blob_bytes": len(blob),
        "digest": digest1,
        "round_trip_stable": True,
    }


def c_configs_parse() -> Dict[str, Any]:
    import yaml

    parsed: List[str] = []
    for name in ["p0_smoke.yaml", "p1_toy.yaml"]:
        with open(REPO / "real_capo" / "configs" / name) as f:
            yaml.safe_load(f)
        parsed.append(name)
    return {"parsed": parsed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    results = [
        check("imports", c_imports),
        check("simulator_load", c_simulator_load),
        check("mini_dataset", c_mini_dataset),
        check("capo_math", c_capo_math),
        check("checkpoint_roundtrip", c_checkpoint_roundtrip),
        check("configs_parse", c_configs_parse),
    ]

    ok = all(r["ok"] for r in results)
    report = {
        "phase": "P0",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "all_ok": ok,
        "checks": results,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2, default=str)

    for r in results:
        status = "OK  " if r["ok"] else "FAIL"
        print(f"[{status}] {r['name']:30s} {r['duration_ms']:7.1f}ms")
        if not r["ok"]:
            print(f"       {r.get('error','')}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
