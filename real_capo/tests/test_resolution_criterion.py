"""CPU tests for the resolution criterion and the deterministic scenario generator."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from real_capo.core.simulator_wrapper import CheckpointableEnv  # noqa: E402
from simulator.actions import Action, ActionType  # noqa: E402
from simulator.core import SimulatorConfig  # noqa: E402
from simulator.faults import stable_hash  # noqa: E402

FLAGS = dict(random_seed=0, strict_resolution=True, gate_time_bonus_on_diagnose=True,
             min_active_actions_for_resolved=1)


def _hard_clock_path(legacy):
    """Diagnose, restart the targets, then burn the clock with SCALE until max_time."""
    env = CheckpointableEnv(config=SimulatorConfig(legacy_clock_resolution=legacy, **FLAGS))
    sc = env.scenarios[-1]
    env.reset(sc.scenario_id)
    targets = list(sc.faults[0].target_services)
    plan = [Action(ActionType.DIAGNOSE, targets[0])] + [Action(ActionType.RESTART, t) for t in targets]
    plan += [Action(ActionType.SCALE, targets[0], {"delta": 10})] * 17
    for a in plan:
        _, _, done, info = env.step(a)
        if done:
            break
    sim = env._env.simulator
    return done, info["episode_result"].resolved, len(sim.fault_injector.active_faults)


def test_stable_hash_value_is_fixed():
    assert stable_hash("a") == int.from_bytes(__import__("hashlib").sha256(b"'a'").digest()[:8], "big")


def test_clock_path_not_resolved_by_default():
    done, resolved, left = _hard_clock_path(legacy=False)
    assert done and left >= 1 and not resolved


def test_clock_path_resolved_with_legacy_flag():
    # Negative control: the legacy flag restores the submitted behaviour (the loophole).
    done, resolved, left = _hard_clock_path(legacy=True)
    assert done and left >= 1 and resolved
