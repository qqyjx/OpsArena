"""CAPO rollout orchestrator: main trajectory + counterfactual branches.

Implements one episode of the training loop:
  1. Reset env on scenario.
  2. Roll main trajectory with policy until done; record per-step
     (obs, action, prompt, completion, logprob, entropy) and a checkpoint
     at each step.
  3. Select top-M fork points by per-step entropy (Eq. 1).
  4. At each fork t*, restore checkpoint, sample K alternative actions,
     roll out each branch to done, score outcomes (Eq. 3).
  5. Build ForkSample list with main and cf scores (ready for Eq. 4 advantage).

Output structure is designed to feed directly into verl or a hand-rolled
optimizer step.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

from simulator.actions import Action, ActionType  # noqa: E402

from real_capo.core.capo_algorithm import (  # noqa: E402
    CapoConfig,
    ForkSample,
    counterfactual_advantage,
    outcome_score,
    select_fork_points,
)
from real_capo.core.llm_policy import LLMPolicy, PolicyStep
from real_capo.core.simulator_wrapper import Checkpoint, CheckpointableEnv
from real_capo.core.ig_validation import (  # noqa: E402
    default_alert_likelihood,
    uniform_prior,
    update_posterior,
)


@dataclass
class Trajectory:
    scenario_id: str
    steps: List[PolicyStep]
    checkpoints: List[Checkpoint]
    resolved: bool
    resolve_step: int
    collateral: float
    done_info: Dict[str, Any] = field(default_factory=dict)
    # Index into `steps` of the on-trajectory action that triggered
    # resolution: the LAST non-NOOP action issued before the env reported
    # done with resolved=True. -1 when unresolved or only NOOPs. Used by
    # Method B to route the resolution credit to the real fix action.
    fix_step_index: int = -1
    # Snapshot of the true root-cause service IDs for this scenario (taken
    # from the simulator at reset). Used by Method A's diagnose-gate.
    true_rootcause_services: set = field(default_factory=set)

    @property
    def score(self) -> float:
        return 0.0  # filled by caller using CapoConfig


@dataclass
class EpisodeResult:
    trajectory: Trajectory
    forks: List[ForkSample]
    main_score: float


def rollout_main(
    env: CheckpointableEnv,
    policy: LLMPolicy,
    scenario_id: Optional[str],
    t_max: int,
) -> Trajectory:
    """Run one main trajectory. Saves a checkpoint before each step so
    forks can restore to any decision point."""
    policy.reset()
    obs, scenario = env.reset(scenario_id=scenario_id)

    steps: List[PolicyStep] = []
    checkpoints: List[Checkpoint] = []
    resolved = False
    resolve_step = t_max
    collateral = 0.0
    last_info: Dict[str, Any] = {}
    # Track the index of the last non-NOOP action so that, on a resolved
    # episode, we can credit the action that actually performed the fix.
    last_active_step = -1

    for t in range(t_max):
        checkpoints.append(env.save())
        action = policy.act(obs)  # policy records PolicyStep internally
        if getattr(action, "action_type", None) is not None and \
                action.action_type != ActionType.NOOP:
            last_active_step = t
        obs, _, done, info = env.step(action)
        last_info = info
        if done:
            epr = info.get("episode_result")
            if epr is not None:
                resolved = bool(getattr(epr, "resolved", False))
                resolve_step = int(getattr(epr, "total_steps", t + 1))
                collateral = float(
                    getattr(epr, "collateral_count", 0.0)
                ) / max(1, len(env._env.simulator.services))
            break

    steps = policy.step_log
    sid = getattr(scenario, "scenario_id", "") if scenario else ""
    # The fix step is the last non-NOOP action, but only meaningful when the
    # episode actually resolved (otherwise no credit to assign).
    fix_idx = last_active_step if (resolved and last_active_step >= 0) else -1
    # Snapshot the true root-cause services from the simulator (set at reset).
    rootcause = set(
        getattr(env._env.simulator, "_true_rootcause_services", set()) or set()
    )
    return Trajectory(
        scenario_id=str(sid),
        steps=steps,
        checkpoints=checkpoints,
        resolved=resolved,
        resolve_step=resolve_step,
        collateral=collateral,
        done_info=last_info,
        fix_step_index=fix_idx,
        true_rootcause_services=rootcause,
    )


def rollout_branch(
    env: CheckpointableEnv,
    policy: LLMPolicy,
    ckpt: Checkpoint,
    alternate_action: Action,
    remaining_steps: int,
) -> Tuple[bool, int, float]:
    """Restore checkpoint, take alternate_action, then roll policy to done.

    Returns (resolved, resolve_step, collateral_fraction).
    """
    env.restore(ckpt)
    policy.reset()

    # First step: the alternate action.
    obs, _, done, info = env.step(alternate_action)
    resolved = False
    resolve_step = remaining_steps
    collateral = 0.0

    if done:
        epr = info.get("episode_result")
        if epr is not None:
            resolved = bool(getattr(epr, "resolved", False))
            resolve_step = int(getattr(epr, "total_steps", 1))
            collateral = float(getattr(epr, "collateral_count", 0.0)) / max(
                1, len(env._env.simulator.services)
            )
        return resolved, resolve_step, collateral

    # Remaining steps: follow current policy.
    for t in range(1, remaining_steps):
        a = policy.act(obs)
        obs, _, done, info = env.step(a)
        if done:
            epr = info.get("episode_result")
            if epr is not None:
                resolved = bool(getattr(epr, "resolved", False))
                resolve_step = int(getattr(epr, "total_steps", t + 1))
                collateral = float(getattr(epr, "collateral_count", 0.0)) / max(
                    1, len(env._env.simulator.services)
                )
            break
    return resolved, resolve_step, collateral


def sample_alternate_actions(
    policy: LLMPolicy,
    observation: Any,
    taken_action: Action,
    K: int,
    seed: int = 0,
) -> List[Action]:
    """Sample K alternative actions at a fork point.

    Currently uses a simple diversification heuristic: vary `action_type`
    across the available options, excluding `taken_action.action_type`.
    When the action space grows (service targeting, params), we'll move
    to re-sampling from the LLM with raised temperature.
    """
    rng = np.random.default_rng(seed)
    atypes = [a for a in ActionType if a != taken_action.action_type]
    rng.shuffle(atypes)
    picks = atypes[: max(0, K)]
    out: List[Action] = []
    for at in picks:
        out.append(
            Action(
                action_type=at,
                service_id=taken_action.service_id,
                parameters=dict(taken_action.parameters or {}),
                reasoning=f"[CF branch — {at.value}]",
            )
        )
    return out


def _potential_trace(steps: List[PolicyStep]) -> List[float]:
    """Negative posterior entropy Φ(s_t) over root-cause candidates along the
    main trajectory. Φ = −H[r | o_≤t]; higher = more information acquired.

    Returns a list of length len(steps)+1: Φ before step 0 (the prior) and
    Φ after each step's observation has been folded into the posterior, so
    that Φ(s_{t+1}) − Φ(s_t) is well-defined for every fork index t.
    """
    from simulator.faults import FaultType

    candidates = [ft.value for ft in FaultType]
    post = uniform_prior(candidates)
    phis: List[float] = [-post.entropy]
    for s in steps:
        post = update_posterior(post, s.observation, default_alert_likelihood)
        phis.append(-post.entropy)
    return phis


def run_episode(
    env: CheckpointableEnv,
    policy: LLMPolicy,
    scenario_id: Optional[str],
    cfg: CapoConfig,
) -> EpisodeResult:
    """One CAPO episode: main + fork-branches + advantage assembly.

    Advantage decomposition (per fork):
        A = A^cf                                  (Eq. 4, primary)
          + broadcast_coef · (J_main − mean_J)    (Method B: GRPO-style routing
                                                    of episode outcome to steps)
          + ig_shaping_coef · (γ·Φ(s') − Φ(s))    (Method A: potential-based IG
                                                    shaping, diagnose-gated)
    """
    main = rollout_main(env, policy, scenario_id, t_max=cfg.t_max_steps)
    main_score = outcome_score(
        resolved=main.resolved,
        resolve_step=main.resolve_step,
        collateral=main.collateral,
        t_max=cfg.t_max_steps,
        cfg=cfg,
    )

    entropies = [s.action_entropy for s in main.steps]

    def _fork_positions() -> List[int]:
        # Fork selection on entropy computed during rollout (default), or
        # uniform random fork placement for the EXP-B ablation control.
        if getattr(cfg, "fork_selection", "entropy") == "random" and cfg.M > 0:
            import random as _rnd
            n = len(main.steps)
            return _rnd.sample(range(n), min(cfg.M, n)) if n else []
        return list(select_fork_points(entropies, M=cfg.M))

    # w/o-CF ablation: train on the single on-policy trajectory, no branches,
    # advantage = episode outcome score (no shaping).
    if getattr(cfg, "trajectory_only", False):
        if getattr(cfg, "trajectory_sample_positions", "all_steps") == "capo_forks":
            # Same positions as the CAPO branch loop below.
            pos = _fork_positions()
            if cfg.include_fix_fork and main.fix_step_index >= 0:
                pos.append(main.fix_step_index)
            pos = [t for t in sorted(set(pos)) if t < len(main.steps)]
        else:
            pos = list(range(len(main.steps)))
        steps = [
            ForkSample(t_star=t, main_score=main_score, cf_scores=[], advantage=main_score)
            for t in pos
        ]
        return EpisodeResult(trajectory=main, forks=steps, main_score=main_score)

    fork_indices = _fork_positions()

    # --- Method B: guarantee the fix action is a fork point ----------------
    # On a resolved episode, the on-trajectory action that performed the fix
    # (last non-NOOP step) is forced into the fork set so the resolution
    # credit lands on the tokens that actually caused the repair, instead of
    # only on the max-entropy exploration steps.
    fix_idx = main.fix_step_index
    if cfg.include_fix_fork and fix_idx >= 0 and fix_idx not in fork_indices:
        fork_indices.append(fix_idx)
    fork_indices = sorted(set(fork_indices))

    # --- Method A: precompute the telescoping IG potential trace -----------
    phis: List[float] = []
    if cfg.ig_shaping_coef != 0.0:
        phis = _potential_trace(main.steps)

    forks: List[ForkSample] = []
    all_branch_scores: List[float] = []  # for the GRPO-style broadcast baseline
    for t_star in fork_indices:
        if t_star >= len(main.checkpoints) or t_star >= len(main.steps):
            continue
        ckpt = main.checkpoints[t_star]
        taken = main.steps[t_star].action
        alternates = sample_alternate_actions(policy, main.steps[t_star].observation, taken, K=cfg.K)
        cf_scores: List[float] = []
        remaining = cfg.t_max_steps - t_star
        for alt in alternates:
            resolved, rstep, coll = rollout_branch(env, policy, ckpt, alt, remaining)
            cf_scores.append(
                outcome_score(
                    resolved=resolved,
                    resolve_step=rstep,
                    collateral=coll,
                    t_max=cfg.t_max_steps,
                    cfg=cfg,
                )
            )
        all_branch_scores.extend(cf_scores)
        s = ForkSample(t_star=t_star, main_score=main_score, cf_scores=cf_scores)
        s.cf_term = counterfactual_advantage(s.main_score, s.cf_scores)
        s.is_fix_fork = (t_star == fix_idx)

        # Method A shaping increment: F = γ·Φ(s') − Φ(s), gated on a DIAGNOSE
        # whose target is a true root-cause service. The diagnose-gate mirrors
        # the strict_resolution diagnose-before-fix invariant — uninformative
        # or off-target probes get zero shaping, so the agent cannot farm IG
        # bonus without genuinely localizing the fault. Telescoping over the
        # full episode keeps the optimum policy-invariant (no 1-step shortcut).
        if cfg.ig_shaping_coef != 0.0 and phis:
            act = main.steps[t_star].action
            on_rootcause = (
                act.action_type == ActionType.DIAGNOSE
                and act.service_id is not None
                and act.service_id in main.true_rootcause_services
            )
            if on_rootcause and (t_star + 1) < len(phis):
                f_shape = cfg.ig_gamma * phis[t_star + 1] - phis[t_star]
                s.shaping_term = cfg.ig_shaping_coef * f_shape

        forks.append(s)

    # --- Method B: broadcast term (computed after all branch scores known) -
    # GRPO-style group-relative baseline: every on-trajectory fork receives a
    # copy of (J_main − mean over all rollouts in this episode group). This
    # routes the sparse resolution outcome to ALL on-trajectory steps, exactly
    # as GRPO does, while the per-fork A^cf stays the primary counterfactual
    # signal. Refinement only — controlled by broadcast_coef (0 ⇒ legacy).
    if cfg.broadcast_coef != 0.0 and forks:
        group = [main_score] + all_branch_scores
        mu = float(np.mean(group)) if group else 0.0
        broadcast = cfg.broadcast_coef * (main_score - mu)
        for s in forks:
            s.broadcast_term = broadcast

    # Assemble the total advantage from its three components.
    for s in forks:
        s.advantage = s.cf_term + s.broadcast_term + s.shaping_term

    return EpisodeResult(trajectory=main, forks=forks, main_score=main_score)
