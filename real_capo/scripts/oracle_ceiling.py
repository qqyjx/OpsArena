#!/usr/bin/env python3
"""Run the Appendix G beam-search oracle on the 300 held-out scenarios.

Literal success requires the original strict resolution criterion. Clearing
also requires an empty fault injector at the end of the episode.
"""

import argparse
import json
import multiprocessing as mp
import pickle
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from real_capo.core.simulator_wrapper import CheckpointableEnv
from simulator.actions import Action, ActionType
from simulator.core import SimulatorConfig
from simulator.services import ServiceState

FLAGS = dict(strict_resolution=True, gate_time_bonus_on_diagnose=True,
             min_active_actions_for_resolved=1, legacy_clock_resolution=True)
N_HELD, T_MAX_STEPS, BEAM = 300, 20, 8
DIFFS = ("easy", "medium", "hard")


def make_env():
    return CheckpointableEnv(config=SimulatorConfig(random_seed=0, **FLAGS))


def lean_save(env):
    """Checkpoint the simulator. The scenario library is constant during search."""
    return pickle.dumps(env._env.simulator, protocol=pickle.HIGHEST_PROTOCOL)


def lean_restore(env, blob):
    env._env.simulator = pickle.loads(blob)


def action_set(services, with_diag=True):
    """Full action set: every action type on every service; SCALE with the
    deltas 1, 10, -10 (cost 10 s per replica); one CONFIG and RATELIMIT variant."""
    acts = [Action(ActionType.NOOP)]
    for s in services:
        if with_diag:
            acts.append(Action(ActionType.DIAGNOSE, s))
        acts += [Action(ActionType.RESTART, s), Action(ActionType.ROLLBACK, s),
                 Action(ActionType.CONFIG, s, {"param": "timeout_ms", "value": 30000.0}),
                 Action(ActionType.ISOLATE, s), Action(ActionType.RATELIMIT, s, {"threshold": 100.0})]
        acts += [Action(ActionType.SCALE, s, {"delta": d}) for d in (1, 10, -10)]
    return acts


def adesc(a):
    return [a.action_type.value, a.service_id, dict(a.parameters)]


def unhealthy(sim):
    return sum(1 for s in sim.services.values()
               if s.state not in (ServiceState.HEALTHY, ServiceState.DEGRADED)
               or s.metrics.error_rate > 0.05)


def state_key(sim):
    return (sim.current_step, round(sim.current_time, 6),
            tuple(sorted(sim._diag_hits_on_rootcause)),
            sum(1 for r in sim.action_history if r.action.action_type.value != "NOOP") > 0,
            tuple(sorted(sim.fault_injector.active_faults)),
            tuple((i, s.state.value, tuple(s.active_faults), s.restart_count,
                   s.config.replicas, s.config.rate_limit)
                  for i, s in sorted(sim.services.items())))


def beam_search(env, sid, objective, beam=BEAM, depth=T_MAX_STEPS, with_diag=True):
    """Beam search with the true state as heuristic. Returns a result dict."""
    env.reset(scenario_id=sid)
    sim = env._env.simulator
    max_time = sim.config.max_time
    acts = action_set(list(sim.services), with_diag)
    assert sim.config.load_pattern == "constant"  # no RNG use inside the simulator
    root = lean_save(env)
    frontier = [(root, [])]
    nodes = 0
    for d in range(depth):
        cand, seen = [], set()
        for ck, hist in frontier:
            for a in acts:
                lean_restore(env, ck)
                _, _, done, info = env.step(a)
                nodes += 1
                if done:
                    er = info["episode_result"]
                    ok = er.resolved and (objective == "literal" or info["active_faults"] == 0)
                    if ok:
                        return dict(found=True, steps=d + 1, nodes=nodes,
                                    time=er.resolution_time,
                                    injector_faults_at_end=info["active_faults"],
                                    plan=[adesc(x) for x in hist + [a]])
                    continue
                sim = env._env.simulator
                k = state_key(sim)
                if k in seen:
                    continue
                seen.add(k)
                nf = len(sim.fault_injector.active_faults)
                miss = 0 if sim._diag_hits_on_rootcause else 1
                h = ((miss, unhealthy(sim), max(0.0, max_time - sim.current_time), nf)
                     if objective == "literal" else (miss, unhealthy(sim), nf))
                cand.append((h, len(cand), lean_save(env), hist + [a]))
        cand.sort(key=lambda c: (c[0], c[1]))
        frontier = [(c[2], c[3]) for c in cand[:beam]]
        if not frontier:
            break
    return dict(found=False, steps=None, nodes=nodes, time=None,
                injector_faults_at_end=None, plan=None)


# Each worker reuses its environment across scenarios.
_ENV = None


def _init():
    global _ENV
    _ENV = make_env()


def _solve(sid):
    return sid, {obj: beam_search(_ENV, sid, obj) for obj in ("literal", "clearing")}


def _exhaustive(item):
    sid, ft = item
    n1, c1 = depth1_check(_ENV, sid)
    n2, c2 = depth2_check(_ENV, sid)
    return sid, ft, n1, c1, n2, c2


def depth1_check(env, sid):
    """Exhaustive: no single action (any type, any service, SCALE delta in
    +-1..10, RATELIMIT with/without threshold, CONFIG on several params) removes
    a fault from the injector, from the initial state and after a root-cause
    DIAGNOSE. Returns (n_actions_tested, n_that_cleared_a_fault)."""
    env.reset(scenario_id=sid)
    sim = env._env.simulator
    base = list(action_set(list(sim.services)))
    extra = []
    for s in sim.services:
        extra += [Action(ActionType.SCALE, s, {"delta": d}) for d in range(-10, 11) if d]
        extra += [Action(ActionType.RATELIMIT, s, {"threshold": None}),
                  Action(ActionType.CONFIG, s, {"param": "replicas", "value": 2}),
                  Action(ActionType.CONFIG, s, {"param": "config_error", "value": 0})]
    n = cleared = 0
    tgt = sorted(sim._true_rootcause_services)[0]
    for pre in ([], [Action(ActionType.DIAGNOSE, tgt)]):
        env.reset(scenario_id=sid)
        for a in pre:
            env.step(a)
        ck = lean_save(env)
        sim = env._env.simulator
        before = len(sim.fault_injector.active_faults)
        for a in base + extra:
            lean_restore(env, ck)
            env.step(a)
            n += 1
            if len(env._env.simulator.fault_injector.active_faults) < before:
                cleared += 1
    return n, cleared


def depth2_check(env, sid):
    """Exhaustive over all ordered pairs of the full action set."""
    env.reset(scenario_id=sid)
    sim = env._env.simulator
    acts = action_set(list(sim.services))
    ck0 = lean_save(env)
    n = cleared = 0
    for a in acts:
        lean_restore(env, ck0)
        env.step(a)
        ck1 = lean_save(env)
        for b in acts:
            lean_restore(env, ck1)
            _, _, done, info = env.step(b)
            n += 1
            if len(env._env.simulator.fault_injector.active_faults) == 0:
                cleared += 1
    return n, cleared



def run(jobs, limit):
    env = make_env()
    held = env.scenarios[-N_HELD:]
    selected = held
    if limit:
        selected = [sc for dn in DIFFS for sc in
                    [s for s in held if s.difficulty.value == dn][:limit]]

    # For each Hard fault type, check the first scenario with the most services.
    best = {}
    for sc in held:
        if sc.difficulty.value == "hard":
            ft = sc.faults[0].fault_type.value
            template = env._env.template_library.get_template(sc.architecture_id)
            size = len(template.get_service_ids())
            if ft not in best or size > best[ft][0]:
                best[ft] = (size, sc.scenario_id)
    representatives = [(sid, ft) for ft, (_, sid) in sorted(best.items())]

    with mp.Pool(jobs, initializer=_init) as pool:
        solved = dict(pool.imap(_solve, [sc.scenario_id for sc in selected]))
        checks = pool.map(_exhaustive, representatives)
    scenarios = {
        sc.scenario_id: dict(difficulty=sc.difficulty.value, targets=sc.faults[0].target_services,
                             **solved[sc.scenario_id])
        for sc in selected
    }
    summary = {}
    for obj in ("literal", "clearing"):
        summary[obj] = {}
        for dn in DIFFS + ("overall",):
            rows = [s for s in scenarios.values() if dn == "overall" or s["difficulty"] == dn]
            count = sum(s[obj]["found"] for s in rows)
            summary[obj][dn] = dict(n=len(rows), resolved=count, rate=count / len(rows))
    nodes = [s[o]["nodes"] for s in scenarios.values() for o in ("literal", "clearing")]
    return dict(
        config=dict(sim_flags=FLAGS, beam_width=BEAM, search_depth=T_MAX_STEPS,
                    held_out=N_HELD, limit_per_difficulty=limit),
        summary=summary, nodes_expanded=dict(total=sum(nodes), max_per_search=max(nodes)),
        scenarios=scenarios,
        hard_exhaustive_checks={
            sid: dict(fault_type=ft, depth1_actions=n1, depth1_cleared=c1,
                      depth2_sequences=n2, depth2_cleared=c2)
            for sid, ft, n1, c1, n2, c2 in checks
        },
    )


def selftest():
    env = make_env()
    held = env.scenarios[-N_HELD:]
    easy = next(s for s in held if s.difficulty.value == "easy")
    hard = next(s for s in held if s.difficulty.value == "hard")
    te, th = easy.faults[0].target_services[0], hard.faults[0].target_services

    def play(sc, acts):
        env.reset(scenario_id=sc.scenario_id)
        for a in acts:
            _, _, done, info = env.step(a)
            if done:
                return info["episode_result"].resolved, info["active_faults"]
        return None, None

    # must PASS
    assert play(easy, [Action(ActionType.DIAGNOSE, te), Action(ActionType.RESTART, te)]) == (True, 0)
    # must FAIL: fix without diagnose (strict criterion rejects it)
    assert play(easy, [Action(ActionType.RESTART, te)]) == (False, 0), "strict gate not active"
    # must FAIL: diagnose a service that is not a root cause, then fix
    other = next(s for s in env._env.simulator.services if s != te)
    assert play(easy, [Action(ActionType.DIAGNOSE, other), Action(ActionType.RESTART, te)]) == (False, 0)
    # hard: literal resolution via the clock, never via clearing
    burn = [Action(ActionType.DIAGNOSE, th[0])] + [Action(ActionType.RESTART, s) for s in th] + \
           [Action(ActionType.SCALE, th[0], {"delta": 10})] * 6
    assert play(hard, burn) == (True, 1)
    # negative control: search without DIAGNOSE in the action set finds nothing on Easy
    r = beam_search(env, easy.scenario_id, "literal", with_diag=False)
    assert r["found"] is False, "search succeeded without DIAGNOSE: criterion too weak"
    # positive search on Easy; clearing objective on Hard finds nothing at beam 2, depth 8
    assert beam_search(env, easy.scenario_id, "literal")["found"] is True
    assert beam_search(env, hard.scenario_id, "clearing", beam=2, depth=8)["found"] is False
    assert beam_search(env, hard.scenario_id, "literal")["found"] is True
    # lean checkpoint == wrapper checkpoint on random branches
    rng = random.Random(0)
    for sc in [x for dn in DIFFS for x in [s for s in held if s.difficulty.value == dn][:3]]:
        env.reset(scenario_id=sc.scenario_id)
        acts = action_set(list(env._env.simulator.services))
        # Take a nonterminal prefix before saving the two checkpoints.
        for _ in range(3):
            _, _, done, _ = env.step(Action(ActionType.DIAGNOSE, rng.choice(list(env._env.simulator.services))))
            assert not done
        full, lean = env.save(), lean_save(env)
        branch = [rng.choice(acts) for _ in range(6)]
        outs = []
        for mode in ("full", "lean"):
            if mode == "full":
                env.restore(full)
            else:
                lean_restore(env, lean)
            tr = []
            for a in branch:
                _, r, done, info = env.step(a)
                tr.append((state_key(env._env.simulator), r, done,
                           info["episode_result"].resolved if done else None))
                if done:
                    break
            outs.append(tr)
        assert outs[0] == outs[1], "lean and wrapper checkpoints diverge"
    print("selftest OK (resolution criteria, search controls, 9 checkpoint comparisons)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 9),
                        help="number of CPU workers (default: 1)")
    parser.add_argument("--limit", type=int, help="search only the first N ids per difficulty")
    parser.add_argument("--output", "--out", type=Path, help="write full results to this JSON file")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.selftest:
        selftest()
        return
    result = run(args.jobs, args.limit)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for objective, counts in result["summary"].items():
        values = (f"{difficulty} {c['resolved']}/{c['n']}" for difficulty, c in counts.items())
        print(objective, ", ".join(values))


if __name__ == "__main__":
    main()
