"""CAPO: Counterfactual Advantage Policy Optimization core algorithm.

Implements:
  - Branch selection via policy entropy (Eq. 1 of paper)
  - Counterfactual advantage estimation (Eq. 4)
  - Outcome score (Eq. 3)
  - Advantage normalization within batch

This module is pure numpy/torch — it does not own the policy or the simulator.
It is plugged into `verl_trainer.py` as the advantage estimator, replacing
GAE/group-relative advantages.

References to paper equations:
  Eq. 1: U(t) = H[pi_theta(·|o_≤t)]
  Eq. 3: J(τ) = α·1[resolved] + β·(T_max - T_resolve)/T_max - λ·Collateral
  Eq. 4: A^cf = J(τ[t*:]) - (1/K) Σ_k J(τ_k^cf[t*:])
  Eq. 5: L_CAPO = -E[Â^cf · log π(a|o)] + β_KL · KL(π || π_ref)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CapoConfig:
    """Hyperparameters for CAPO. Paper default: M=3, K=3, α=1.0, β=0.3, λ=0.5."""
    M: int = 3  # number of decision points to fork per episode
    K: int = 3  # number of counterfactual branches per fork
    alpha: float = 1.0  # resolution reward weight
    beta: float = 0.3  # time-efficiency weight
    lambda_collateral: float = 0.5  # collateral penalty weight
    beta_kl: float = 0.02  # KL regularization weight
    normalize_advantages: bool = True
    eps: float = 1e-6
    t_max_steps: int = 100
    # Fork-point selection strategy: "entropy" (default, top-M by per-step
    # policy entropy, Eq. 1 of the paper) or "random" (uniform without
    # replacement — the EXP-B ablation control requested by the meta-review).
    fork_selection: str = "entropy"
    # --- Method B: credit assignment to the actual fix action -------------
    # When True, and the main trajectory resolved, the on-trajectory action
    # that triggered resolution (the last non-NOOP fix step) is ALWAYS added
    # as a fork point, on top of the top-M max-entropy forks. This guarantees
    # the α·resolved credit lands on the tokens that caused the fix rather
    # than on an entropy-selected exploration step that is causally unrelated.
    # Default False preserves the v6_clean / noCF / p3-baseline behavior.
    include_fix_fork: bool = False
    # Episode-level outcome advantage, GRPO-style, broadcast to every
    # on-trajectory fork as a REFINEMENT term added to the counterfactual
    # term: A_total = A^cf + broadcast_coef * (J_main - mean(all_branch_J)).
    # This routes the sparse resolution signal to all on-trajectory steps
    # (like GRPO's group-relative baseline) while keeping A^cf as the primary
    # counterfactual estimator. Default 0.0 = pure-counterfactual (legacy).
    broadcast_coef: float = 0.0
    # --- Method A: IG potential-based reward shaping ----------------------
    # Dense intermediate reward F = γ·Φ(s') − Φ(s) with Φ = negative posterior
    # entropy over root causes (information acquired). Potential-based ⇒
    # telescoping ⇒ policy-invariant optimum, no 1-step shortcut. The per-step
    # shaping increment is added to a fork's advantage only when the step is a
    # DIAGNOSE that hit a true root-cause service (diagnose-gate), mirroring
    # the strict_resolution diagnose-before-fix invariant. Default 0.0 = off.
    ig_shaping_coef: float = 0.0
    ig_gamma: float = 0.99  # discount in the telescoping potential term
    # --- w/o-CF ablation (paper RQ3) --------------------------------------
    # When True, no fork points and no counterfactual branches are used:
    # every step of the main trajectory becomes one training sample whose
    # advantage is the episode outcome score J_main (batch z-normalised by
    # the trainer). With M=K=0 and this flag off, run_episode returns no
    # samples and the trainer never updates the adapter.
    trajectory_only: bool = False
    # Sample positions when trajectory_only is true. "all_steps" (default):
    # one sample per step of the main trajectory. "capo_forks": one sample per
    # CAPO fork position (top-M entropy steps, plus the fix step when
    # include_fix_fork), with no branches (w/o-CF ablation with CAPO sample positions).
    trajectory_sample_positions: str = "all_steps"


def outcome_score(
    resolved: bool,
    resolve_step: int,
    collateral: float,
    t_max: int,
    cfg: CapoConfig,
) -> float:
    """Eq. 3. Larger is better."""
    time_frac = max(0.0, (t_max - min(resolve_step, t_max)) / max(1, t_max))
    return cfg.alpha * (1.0 if resolved else 0.0) + cfg.beta * time_frac - cfg.lambda_collateral * collateral


def select_fork_points(
    per_step_entropy: List[float],
    M: int,
) -> List[int]:
    """Select top-M decision points by action-distribution entropy (Eq. 1).

    Returns indices into the trajectory. Stable-sorted; ties broken by
    earlier step preference (encourages early probing).
    """
    if not per_step_entropy:
        return []
    order = np.argsort(-np.asarray(per_step_entropy), kind="stable")
    picks = sorted(order[:M].tolist())
    return picks


@dataclass
class BranchResult:
    """Outcome of one counterfactual branch after a fork."""
    resolved: bool
    resolve_step: int
    collateral: float
    branch_score: float = 0.0


@dataclass
class ForkSample:
    """A (decision point, main action, K counterfactual branches) triple."""
    t_star: int
    main_score: float
    cf_scores: List[float]
    advantage: float = 0.0
    # Decomposition of `advantage` for diagnostics / RQ2 (Theorem 1):
    #   advantage = cf_term + broadcast_term + shaping_term
    cf_term: float = 0.0          # A^cf = main - mean(cf)  (Eq. 4)
    broadcast_term: float = 0.0   # broadcast_coef · (J_main - mean(all branch J))
    shaping_term: float = 0.0     # ig_shaping_coef · (γ·Φ(s') − Φ(s)), diag-gated
    is_fix_fork: bool = False     # True if this fork is the resolution fix step


def counterfactual_advantage(
    main_score: float,
    cf_scores: List[float],
) -> float:
    """Eq. 4. Positive => main action beats counterfactual average."""
    if not cf_scores:
        return 0.0
    return main_score - float(np.mean(cf_scores))


def normalize_batch_advantages(samples: List[ForkSample], eps: float = 1e-6) -> List[ForkSample]:
    """Batch z-score normalization (paper: Â = (A - μ) / (σ + ε))."""
    if not samples:
        return samples
    advs = np.asarray([s.advantage for s in samples], dtype=np.float64)
    mu = float(advs.mean())
    sigma = float(advs.std())
    for s in samples:
        s.advantage = (s.advantage - mu) / (sigma + eps)
    return samples


def capo_policy_loss(
    log_probs: "np.ndarray | None",
    advantages: "np.ndarray | None",
    kl_per_token: "np.ndarray | None",
    beta_kl: float,
) -> float:
    """Eq. 5 scalar (for analysis). Training path should use the torch
    equivalent inside verl_trainer.py — this is a numpy reference
    for unit tests and offline analysis."""
    if log_probs is None or advantages is None:
        return 0.0
    pg = -float(np.mean(advantages * log_probs))
    if kl_per_token is not None:
        pg = pg + beta_kl * float(np.mean(kl_per_token))
    return pg


def empirical_information_gain(
    posterior_before: np.ndarray,
    posterior_after: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Discrete posterior IG: H[r|o_≤t] - H[r|o_≤t, o_{t+1}].

    Used for Theorem 1 validation (advantage ∝ IG). Inputs are normalized
    posterior distributions over the root-cause space R.
    """
    h_before = -float(np.sum(posterior_before * np.log(posterior_before + eps)))
    h_after = -float(np.sum(posterior_after * np.log(posterior_after + eps)))
    return h_before - h_after
