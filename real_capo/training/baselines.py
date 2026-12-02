"""P3 baseline implementations (skeletons).

All baselines share the same rollout infrastructure (`capo_rollout.run_episode`)
and policy interface (`LLMPolicy`), differing only in how they turn
trajectories into gradient updates.

Under matched-budget comparison (paper Table 3 ablation), all methods must:
  - Use the same LLM backbone and LoRA config
  - Run the same total number of rollouts per episode
    (CAPO default: 1 main + M·K counterfactual = 1 + 9 = 10)
  - Use the same env + scenarios + seed schedule

Baselines in scope for P3 (6 methods, paper subset):
  1. ReAct — prompting only, no training
  2. SFT-Synthetic — supervised FT on 20k synthetic trajectories
  3. GRPO — group-relative advantage
  4. RLOO — leave-one-out advantage
  5. Agent-R1 — trajectory-reward policy gradient
  6. iStar — information-structure aware (approximate proxy)

The skeletons define the `update(trajectory, forks, ...)` hook each
baseline owns. The outer driver loops episodes and calls
`baseline.update(...)` in place of CAPO's advantage-weighted update.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

from real_capo.core.capo_algorithm import CapoConfig, ForkSample, outcome_score


@dataclass
class BaselineSample:
    prompt: str
    completion: str
    advantage: float


# --- Baseline 1: ReAct (prompting, no training) ---


class ReActBaseline:
    """ReAct is inference-only: no gradient updates, no LoRA adapter.

    The `update` hook is a no-op so ReAct can be plugged into the
    same driver for apples-to-apples evaluation."""

    name = "react"
    does_training = False

    def update(self, *args, **kwargs) -> Dict[str, Any]:
        return {"loss": 0.0, "no_op": True}


# --- Baseline 2: SFT-Synthetic ---


class SftSyntheticBaseline:
    """Supervised FT on 20k synthetic trajectories.

    Data generation runs offline (scripts/generate_synthetic_trajectories.py)
    and produces (prompt, completion) pairs where completion is the
    rule-based agent's action. Training is vanilla LM causal LM NLL —
    advantage is ignored."""

    name = "sft_syn"
    does_training = True

    def __init__(self, training_data: Sequence[Dict[str, str]]):
        self._data = list(training_data)

    def update(self, model, tokenizer, optimizer, batch) -> Dict[str, Any]:
        import torch

        total = 0.0
        for s in batch:
            enc = tokenizer(s["prompt"] + s["completion"], return_tensors="pt").to(model.device)
            out = model(**enc, labels=enc["input_ids"])
            loss = out.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        return {"loss": total / max(1, len(batch))}


# --- Baseline 3: GRPO (group-relative PG) ---


class GrpoBaseline:
    """GRPO: within a group of K rollouts sharing the same starting state
    (here, the same episode), advantage = (r_i - mean(r)) / (std(r) + eps).

    Unlike CAPO, GRPO does NOT use counterfactual alternative actions —
    its K rollouts are all sampled from the same policy at the same
    decision point."""

    name = "grpo"
    does_training = True

    def __init__(self, cfg: CapoConfig):
        self.cfg = cfg

    def update(self, model, tokenizer, optimizer, samples: List[BaselineSample]) -> Dict[str, Any]:
        import torch

        if not samples:
            return {"loss": 0.0}

        # Group-relative normalization.
        advs = np.array([s.advantage for s in samples], dtype=np.float64)
        advs = (advs - advs.mean()) / (advs.std() + 1e-6)

        total = 0.0
        for s, a in zip(samples, advs):
            enc_full = tokenizer(s.prompt + s.completion, return_tensors="pt").to(model.device)
            enc_p = tokenizer(s.prompt, return_tensors="pt").to(model.device)
            p_len = enc_p["input_ids"].shape[1]
            out = model(**enc_full)
            logits = out.logits[:, p_len - 1 : -1, :]
            labels = enc_full["input_ids"][:, p_len:]
            logp = torch.log_softmax(logits, dim=-1)
            chosen = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum()
            loss = -(float(a) * chosen)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.item())

        return {"loss": total / len(samples)}


# --- Baseline 4: RLOO (leave-one-out) ---


class RlooBaseline:
    """RLOO advantage: for each of K rollouts in a group, advantage is
    r_i minus the mean of the OTHER K-1 rollouts (not including i).
    Reduces variance relative to group-relative baseline."""

    name = "rloo"
    does_training = True

    def update(self, model, tokenizer, optimizer, samples: List[BaselineSample]) -> Dict[str, Any]:
        import torch

        if len(samples) < 2:
            return {"loss": 0.0}

        scores = np.array([s.advantage for s in samples], dtype=np.float64)
        total_s = scores.sum()
        advs = (scores - (total_s - scores) / (len(scores) - 1))

        total = 0.0
        for s, a in zip(samples, advs):
            enc_full = tokenizer(s.prompt + s.completion, return_tensors="pt").to(model.device)
            enc_p = tokenizer(s.prompt, return_tensors="pt").to(model.device)
            p_len = enc_p["input_ids"].shape[1]
            out = model(**enc_full)
            logits = out.logits[:, p_len - 1 : -1, :]
            labels = enc_full["input_ids"][:, p_len:]
            logp = torch.log_softmax(logits, dim=-1)
            chosen = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum()
            loss = -(float(a) * chosen)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.item())

        return {"loss": total / len(samples)}


# --- Baseline 5: Agent-R1 (trajectory-reward PG) ---


class AgentR1Baseline:
    """Agent-R1: per-trajectory scalar reward becomes the advantage for
    every (prompt, completion) pair in that trajectory.

    Naive policy gradient; no counterfactual; no group-relative normalization.
    Tends to have high variance, which motivates CAPO."""

    name = "agent_r1"
    does_training = True

    def update(self, model, tokenizer, optimizer, samples: List[BaselineSample]) -> Dict[str, Any]:
        import torch

        total = 0.0
        for s in samples:
            enc_full = tokenizer(s.prompt + s.completion, return_tensors="pt").to(model.device)
            enc_p = tokenizer(s.prompt, return_tensors="pt").to(model.device)
            p_len = enc_p["input_ids"].shape[1]
            out = model(**enc_full)
            logits = out.logits[:, p_len - 1 : -1, :]
            labels = enc_full["input_ids"][:, p_len:]
            logp = torch.log_softmax(logits, dim=-1)
            chosen = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum()
            loss = -(s.advantage * chosen)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.item())

        return {"loss": total / max(1, len(samples))}


# --- Baseline 6: iStar (info-structure aware) ---


class IStarBaseline:
    """iStar: upweights steps where the action changed the observed
    metric vector substantially (proxy for information gain without
    counterfactual rollouts).

    Concretely, for each step compute
       delta_i = ||obs_{t+1}_norm - obs_t_norm||_2
    and use (delta_i - mean(delta)) / std(delta) as the PG advantage.
    This is a cheaper proxy than CAPO and tends to correlate with IG
    but without the interventional structure."""

    name = "istar"
    does_training = True

    def update(self, model, tokenizer, optimizer, samples: List[BaselineSample]) -> Dict[str, Any]:
        import torch

        if not samples:
            return {"loss": 0.0}

        # Advantages here are pre-computed by the driver as
        # observation-delta magnitudes (not counterfactual).
        total = 0.0
        for s in samples:
            enc_full = tokenizer(s.prompt + s.completion, return_tensors="pt").to(model.device)
            enc_p = tokenizer(s.prompt, return_tensors="pt").to(model.device)
            p_len = enc_p["input_ids"].shape[1]
            out = model(**enc_full)
            logits = out.logits[:, p_len - 1 : -1, :]
            labels = enc_full["input_ids"][:, p_len:]
            logp = torch.log_softmax(logits, dim=-1)
            chosen = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum()
            loss = -(s.advantage * chosen)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.item())

        return {"loss": total / len(samples)}


BASELINES: Dict[str, Any] = {
    "react": ReActBaseline,
    "sft_syn": SftSyntheticBaseline,
    "grpo": GrpoBaseline,
    "rloo": RlooBaseline,
    "agent_r1": AgentR1Baseline,
    "istar": IStarBaseline,
}
