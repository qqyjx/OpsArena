"""Regression tests for the CONFIG action's type handling.

An agent action must never be able to crash the simulator. Before 2026-07-24
`_execute_config` wrote whatever the LLM emitted straight into the service
config, so `CONFIG service=x param=replicas value=<word>` left a string in a
numeric field and the next `_update_all_services` died with
`TypeError: can't multiply sequence by non-int of type 'float'`, killing the
training process. Run with: python -m pytest experiments/simulator/test_config_action_types.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from simulator.actions import Action, ActionExecutor, ActionType  # noqa: E402
from simulator.architecture import ArchitectureTemplateLibrary  # noqa: E402
from simulator.core import Simulator, SimulatorConfig  # noqa: E402


def _sim():
    sim = Simulator(config=SimulatorConfig(max_steps=20, max_time=20.0))
    template = ArchitectureTemplateLibrary().get_all_templates()[0]
    sim.load_architecture(template)
    sim.reset()
    return sim


def _first_service(sim):
    return next(iter(sim.services))


def _config(sim, param, value):
    ex = ActionExecutor(sim)
    return ex.execute(Action(action_type=ActionType.CONFIG,
                             service_id=_first_service(sim),
                             parameters={"param": param, "value": value}))


def test_non_numeric_value_is_rejected_not_written():
    sim = _sim()
    sid = _first_service(sim)
    before = sim.services[sid].config.replicas
    res = _config(sim, "replicas", "three")
    assert res.success is False, "a non-numeric replicas value must be rejected"
    assert sim.services[sid].config.replicas == before, "config must be untouched"
    assert isinstance(sim.services[sid].config.replicas, int)


def test_simulator_survives_the_rejected_action():
    """The failure mode was one step later, in the metrics update."""
    sim = _sim()
    _config(sim, "replicas", "three")
    sim.step(Action(action_type=ActionType.NOOP, service_id=None, parameters={}))
    for svc in sim.services.values():
        assert isinstance(svc.metrics.requests_per_sec, (int, float))


def test_numeric_string_is_coerced():
    sim = _sim()
    sid = _first_service(sim)
    res = _config(sim, "replicas", "4")
    assert res.success is True
    assert sim.services[sid].config.replicas == 4
    assert isinstance(sim.services[sid].config.replicas, int)


def test_valid_int_still_applies_unchanged():
    sim = _sim()
    sid = _first_service(sim)
    res = _config(sim, "replicas", 6)
    assert res.success is True
    assert sim.services[sid].config.replicas == 6


if __name__ == "__main__":
    import traceback
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception:
                failures += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    raise SystemExit(1 if failures else 0)
