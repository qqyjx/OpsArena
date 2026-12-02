"""verl trainer skeleton for CAPO.

verl's PPO trainer expects a reward model or per-token reward. CAPO's
advantage is already computed at decision-point granularity from
counterfactual rollouts, so we plug it as a `custom_advantage_fn` and
disable GAE.

This file is a skeleton — the full wiring to verl's ray-worker DAG is
done in `scripts/p1_train.sh` via a YAML config that points to this
module's `build_trainer` entry point.

Why this abstraction:
  - verl owns the policy (FSDP sharded), optimizer, LoRA adapter, KL ref.
  - We own: rollout orchestration, checkpoint forks, advantage computation.
  - The interface between the two is `batch = {..., 'advantages': ...}`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from real_capo.core.capo_algorithm import (
    CapoConfig,
    ForkSample,
    counterfactual_advantage,
    normalize_batch_advantages,
    outcome_score,
    select_fork_points,
)


@dataclass
class TrainerConfig:
    model_path: str
    output_dir: str
    lora_rank: int = 32
    lora_alpha: int = 64
    learning_rate: float = 5e-6
    train_batch_size: int = 4
    mini_batch_size: int = 1
    kl_coef: float = 0.02
    total_episodes: int = 200
    checkpoint_every: int = 50
    seed: int = 42


class CapoVerlTrainer:
    """Adapter over verl's PPO trainer that injects CAPO advantages.

    Lifecycle per episode:
      1. Sample main trajectory with current policy (vLLM).
      2. Select top-M fork points by per-step entropy.
      3. For each fork point, snapshot env, sample K alternative actions,
         rollout each branch, compute outcome score (Eq. 3).
      4. Compute counterfactual advantage (Eq. 4), batch-normalize.
      5. Hand advantages to verl's update step (Eq. 5: advantage-weighted
         log-likelihood + KL regularization vs frozen ref policy).
    """

    def __init__(self, cfg: TrainerConfig, capo_cfg: CapoConfig):
        self.cfg = cfg
        self.capo_cfg = capo_cfg
        self._verl: Any = None

    def build(self) -> None:
        """Construct verl's ray-based PPO workers. Lazy-imported."""
        try:
            from verl.trainer.ppo import RayPPOTrainer  # type: ignore
        except ImportError:  # pragma: no cover
            # Fallback for API changes; actual path wired via p1_train.sh.
            raise RuntimeError(
                "verl import failed — check the training environment (see README)"
            )
        # We do NOT construct the full trainer at import time; the P1 script
        # calls verl's hydra config machinery. `build` is a hook for the
        # config-driven path to inject our advantage computation.
        self._verl = RayPPOTrainer

    def compute_capo_advantages(
        self,
        fork_samples: List[ForkSample],
    ) -> np.ndarray:
        """Given fork samples with filled main/cf scores, compute normalized
        advantages. This is what verl's advantage_fn hook calls."""
        for s in fork_samples:
            s.advantage = counterfactual_advantage(s.main_score, s.cf_scores)
        if self.capo_cfg.normalize_advantages:
            fork_samples = normalize_batch_advantages(fork_samples, eps=self.capo_cfg.eps)
        return np.array([s.advantage for s in fork_samples], dtype=np.float32)


def build_trainer(cfg_path: str) -> CapoVerlTrainer:
    """Entry point for verl's config-driven instantiation."""
    import yaml  # noqa: F401

    with open(cfg_path) as f:
        raw = yaml.safe_load(f)
    tcfg = TrainerConfig(**raw["trainer"])
    ccfg = CapoConfig(**raw["capo"])
    return CapoVerlTrainer(tcfg, ccfg)
