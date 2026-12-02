#!/usr/bin/env python3
"""Generate synthetic trajectories for SFT-Synthetic baseline (paper Table 1).

Pairs RuleBasedAgent's action choices with the LLMPolicy's ACTION-first
prompt template, producing (prompt, completion) supervision pairs for
causal-LM SFT. Per paper: SFT-Synthetic trains on 20k such pairs.

Output: real_capo/data/sft_synthetic.jsonl  (one JSON object per line)
        Each: {"prompt": str, "completion": str, "scenario_id": str,
               "step": int, "action_type": str}

Pure CPU. Safe to run alongside ongoing P2 training.

Usage:
    python generate_synthetic_trajectories.py --num-trajectories 1000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from real_capo.core.simulator_wrapper import CheckpointableEnv  # noqa: E402
from real_capo.core.llm_policy import LLMPolicy  # noqa: E402
from agents.base import RuleBasedAgent, AgentConfig, BaseAgent  # noqa: E402
from simulator.actions import Action, ActionType  # noqa: E402
from simulator.observation import Observation  # noqa: E402


class SmartTeacher(BaseAgent):
    """Alert-driven teacher: maps alert severity + metric thresholds to actions.

    Default RuleBasedAgent's thresholds are too conservative and rarely fire,
    producing NOOP-only synthetic data. SmartTeacher uses the simulator's
    own alert annotations (which fire at the same anomaly criteria the
    paper's evaluator uses), giving SFT-Syn a meaningful action distribution.
    """

    PRIORITY = {
        "HIGH": 0,
        "MEDIUM": 1,
        "LOW": 2,
    }

    def __init__(self, config=None):
        super().__init__(config)
        # Per-service diagnosis count: first alert -> DIAGNOSE, subsequent -> escalate.
        self._diag_count: Dict[str, int] = {}

    def reset(self):
        super().reset()
        self._diag_count = {}

    def act(self, observation: Observation) -> Action:
        alerts = sorted(
            getattr(observation, "alerts", []) or [],
            key=lambda a: self.PRIORITY.get(a.get("severity", "LOW"), 9),
        )
        if alerts:
            top = alerts[0]
            sid = top.get("service_id", "unknown")
            sev = top.get("severity", "LOW")
            atype_str = top.get("type", "")
            n_seen = self._diag_count.get(sid, 0)
            self._diag_count[sid] = n_seen + 1

            if n_seen == 0:
                # First alert on this service -> diagnose.
                return Action(action_type=ActionType.DIAGNOSE, service_id=sid,
                              reasoning=f"first {sev} alert: {atype_str}")
            elif n_seen == 1:
                # Persistent alert -> escalate based on type keyword.
                if "error" in atype_str or "down" in atype_str:
                    return Action(action_type=ActionType.RESTART, service_id=sid,
                                  reasoning=f"persistent {atype_str} on {sid}")
                if "saturation" in atype_str or "cpu" in atype_str or "mem" in atype_str:
                    return Action(action_type=ActionType.SCALE, service_id=sid,
                                  parameters={"delta": 2},
                                  reasoning=f"persistent saturation")
                if "latency" in atype_str:
                    return Action(action_type=ActionType.RATELIMIT, service_id=sid,
                                  reasoning="latency spike — rate limit upstream")
                return Action(action_type=ActionType.CONFIG, service_id=sid,
                              parameters={"key": "log_level", "value": "DEBUG"},
                              reasoning=f"persistent {atype_str}, tweak config")
            else:
                # Third+ alert -> isolate and rollback as last resort.
                if n_seen == 2:
                    return Action(action_type=ActionType.ISOLATE, service_id=sid,
                                  reasoning=f"3rd alert on {sid}, isolate")
                return Action(action_type=ActionType.ROLLBACK, service_id=sid,
                              reasoning=f"chronic alert on {sid}, rollback")

        # No alerts: metric tail.
        for sid, m in observation.metrics.items():
            if m.get("cpu_util", 0) > 0.85 or m.get("mem_util", 0) > 0.85:
                return Action(action_type=ActionType.SCALE, service_id=sid,
                              parameters={"delta": 1}, reasoning="high resource")
            if m.get("latency_p99", 0) > 500:
                return Action(action_type=ActionType.DIAGNOSE, service_id=sid,
                              reasoning="latency spike")

        return Action(action_type=ActionType.NOOP, reasoning="system healthy")


# Mirror LLMPolicy's prompt template so SFT teaches the same format CAPO uses.
PROMPT_TEMPLATE = LLMPolicy._ACTION_FIRST_TEMPLATE


def render_prompt(policy_helper: LLMPolicy, observation: Any) -> str:
    """Reuse LLMAgent's encode_observation + format helpers via a stub
    LLMPolicy instance, to keep prompt format identical to training-time."""
    obs_text = policy_helper.encode_observation(observation)
    action_history = policy_helper._format_action_history()
    hypotheses = policy_helper._format_hypotheses()
    return PROMPT_TEMPLATE.format(
        observation=obs_text,
        action_history=action_history,
        hypotheses=hypotheses,
        action_space=policy_helper.get_action_space_description(),
    )


def render_completion(action: Action) -> str:
    """Format action as the canonical ACTION-first completion string."""
    name = action.action_type.value
    svc = action.service_id or "none"
    reason = (action.reasoning or "rule-based decision").replace("\n", " ").strip()
    return f" {name} service={svc}\nREASON: {reason}"


def _stub_policy() -> LLMPolicy:
    """Cheap LLMPolicy without a real generate function — used only for
    its observation-encoding helpers (no model calls)."""
    from real_capo.core.llm_policy import GenerateCall

    def _noop(*args, **kwargs):
        return {"text": "", "logprob": None, "token_logprobs": None}

    return LLMPolicy(generate=GenerateCall(fn=_noop), config=AgentConfig())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-trajectories", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--output", default="real_capo/data/sft_synthetic.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    helper = _stub_policy()
    env = CheckpointableEnv()
    teacher = SmartTeacher(AgentConfig())
    scenarios = list(env.scenarios)

    print(f"[gen] {len(scenarios)} scenarios, target {args.num_trajectories} trajectories", flush=True)

    pairs_written = 0
    trajectories = 0
    t0 = time.time()
    with out_path.open("w") as f:
        for i in range(args.num_trajectories):
            sc = scenarios[i % len(scenarios)]
            sid = getattr(sc, "scenario_id", str(i))
            obs, _ = env.reset(scenario_id=sid)
            helper.reset()
            teacher.reset()
            for t in range(args.max_steps):
                # Build prompt with helper (uses LLMAgent state for history/hypotheses).
                prompt = render_prompt(helper, obs)
                # Teacher chooses action by rules.
                a = teacher.act(obs)
                completion = render_completion(a)
                f.write(json.dumps({
                    "prompt": prompt,
                    "completion": completion,
                    "scenario_id": str(sid),
                    "step": t,
                    "action_type": a.action_type.value,
                    "service_id": a.service_id,
                }) + "\n")
                pairs_written += 1
                obs, _, done, info = env.step(a)
                # Update helper state via the standard observe_result hook so
                # _format_action_history sees the dict shape it expects.
                helper.observe_result(a, {"success": True, "info": info})
                if done:
                    break
            trajectories += 1
            if (i + 1) % 100 == 0:
                rate = pairs_written / max(time.time() - t0, 1e-3)
                print(f"[gen] {i+1}/{args.num_trajectories} traj | {pairs_written} pairs | "
                      f"{rate:.1f}/s", flush=True)

    print(f"[gen] DONE: {trajectories} trajectories, {pairs_written} pairs -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
