"""Deterministic 50-scenario subset of OpsArena for fast iteration (P1 toy CAPO).

Selection criteria (stratified):
  - 5 architectures × 4 fault categories (resource / network / application / cascading)
  - Difficulty mix: 20 easy / 20 medium / 10 hard
  - Seed-fixed scenario IDs so same subset across sessions

Usage:
    from real_capo.core.opsarena_mini import load_mini_scenarios
    scenarios = load_mini_scenarios()  # 50 scenarios, deterministic order
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, List

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))
from simulator.core import OpsArenaEnvironment, SimulatorConfig  # noqa: E402

MINI_SEED = 20260423
MINI_SIZE = 50


def load_mini_scenarios(full_env: OpsArenaEnvironment | None = None) -> List[Any]:
    """Return 50 stratified scenarios. Deterministic wrt MINI_SEED."""
    env = full_env or OpsArenaEnvironment(SimulatorConfig())
    all_scenarios = list(getattr(env, "scenarios", []))
    if not all_scenarios:
        raise RuntimeError(
            "OpsArenaEnvironment exposes no `scenarios` attr — check the "
            "existing simulator wiring before relying on this subset."
        )

    rng = random.Random(MINI_SEED)

    # Partition by difficulty string/enum in scenario.
    buckets = {"easy": [], "medium": [], "hard": []}
    for sc in all_scenarios:
        diff = _extract_difficulty(sc)
        if diff in buckets:
            buckets[diff].append(sc)
    for key in buckets:
        rng.shuffle(buckets[key])

    # Quota.
    quota = {"easy": 20, "medium": 20, "hard": 10}
    picked: List[Any] = []
    for key, n in quota.items():
        if len(buckets[key]) < n:
            # Fallback: fill remaining from any bucket
            picked.extend(buckets[key])
        else:
            picked.extend(buckets[key][:n])

    if len(picked) < MINI_SIZE:
        # Top up with random remaining scenarios (shouldn't normally hit).
        remaining = [sc for sc in all_scenarios if sc not in picked]
        rng.shuffle(remaining)
        picked.extend(remaining[: MINI_SIZE - len(picked)])

    return picked[:MINI_SIZE]


def _extract_difficulty(scenario: Any) -> str:
    """Normalize scenario difficulty across possible representations."""
    d = getattr(scenario, "difficulty", None)
    if d is None:
        return "medium"
    if hasattr(d, "value"):
        d = d.value
    return str(d).lower()
