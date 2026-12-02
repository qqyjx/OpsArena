"""LLM policy: observation -> prompt -> Action parse.

Bridges the frozen OpsArena observation schema to an LLM chat interface.
Reuses `experiments/core/agents/base.py:LLMAgent` helpers (encode_observation,
parse_action, five-step reasoning prompt) but swaps the mocked
`_simulate_llm_response` for a real sampling call (HF generate or vLLM).

Provides:
  - `LLMPolicy.act(observation)` -> (Action, meta)
     meta = {"prompt": str, "completion": str, "raw_logprob": float|None}
  - `LLMPolicy.per_step_entropy` — populated for fork-point selection
  - `LLMPolicy.teacher_forced_logprob(prompt, completion)` — for Eq. 5
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))
from simulator.actions import Action, ActionType  # noqa: E402
from simulator.observation import Observation  # noqa: E402
from agents.base import AgentConfig, LLMAgent  # noqa: E402


@dataclass
class GenerateCall:
    """Signature: callable(prompt: str, *, max_tokens: int, temperature: float,
    seed: int) -> {"text": str, "logprob": float | None,
                    "token_logprobs": List[float] | None}"""

    fn: Callable[..., Dict[str, Any]]


@dataclass
class PolicyStep:
    """One decision-point's record. Populated by `LLMPolicy.act`."""
    observation: Observation
    action: Action
    prompt: str
    completion: str
    completion_logprob: Optional[float]  # sum log π(tokens)
    action_entropy: float  # proxy for Eq. 1 U(t)
    step_index: int


class LLMPolicy(LLMAgent):
    """Real LLM agent. Inherits observation encoding + action parsing from the
    stub `LLMAgent` but replaces the mock completion path."""

    # Override LLMAgent's verbose 4-section prompt with an ACTION-first
    # template so the action survives even tight max_new_tokens budgets.
    # The action line is ALWAYS the first non-blank line of the response,
    # which `parse_action` regex matches via `(?:ACTION[:\\s]*)?(\\w+) ...`.
    _ACTION_FIRST_TEMPLATE = """You are an SRE diagnosing and remediating a microservice incident.

Current observation:
{observation}

Recent actions:
{action_history}

Current hypotheses: {hypotheses}

{action_space}

Respond in this EXACT format on two lines, ACTION first:
ACTION: <NAME> service=<service_id>
REASON: <one short sentence>

<NAME> must be one of: RESTART, SCALE, RATELIMIT, ROLLBACK, ISOLATE, CONFIG, DIAGNOSE, NOOP.

Decision rules (CRITICAL — follow exactly):
1. If "Recent actions" contains NO DIAGNOSE entry: your next ACTION MUST be DIAGNOSE on the most degraded/unhealthy service in the observation.
2. If "Recent actions" contains AT LEAST ONE DIAGNOSE entry on a service that is still DEGRADED, UNHEALTHY, or DOWN in the current observation: that service is your CONFIRMED root cause; your next ACTION MUST be a FIX action on that same service. NEVER DIAGNOSE the same service twice.
   - RESTART for runtime/resource faults (CPU throttle, memory pressure/leak, disk I/O, crashes).
   - ROLLBACK for config-error, dependency-failure, cert-expiry, race-condition, deadlock.
   - SCALE +N for capacity pressure; RATELIMIT to shed excessive load.
   - CONFIG to adjust misconfigurations; ISOLATE to quarantine cascading failures.
3. NOOP only when ALL services are HEALTHY in the current observation.

The episode resolves only when a FIX action restores all services to HEALTHY.
Continuing to DIAGNOSE after a root cause is identified WILL FAIL the episode.

ACTION:"""

    def __init__(
        self,
        generate: GenerateCall,
        config: Optional[AgentConfig] = None,
        temperature: float = 0.8,
        max_tokens: int = 384,
    ):
        super().__init__(config=config, llm_client=None)
        self._generate = generate
        self._temperature = temperature
        self._max_tokens = max_tokens
        # Sampling seeds are derived from the prompt (see _deterministic_seed),
        # which makes repeated rollouts from an identical state bit-identical.
        # That is what we want for counterfactual branches — CAPO's forks get
        # their diversity from forced alternate actions, not from sampling — but
        # it silently degenerates any baseline whose group is meant to be G
        # *independent* rollouts (GiGPO): all G members come out as the same
        # trajectory, so the group-relative advantage is identically zero.
        # Callers that need genuinely distinct rollouts set seed_salt per member;
        # it stays deterministic given (episode, member), so runs still replay.
        self.seed_salt: int = 0
        self.per_step_entropy: List[float] = []
        self.step_log: List[PolicyStep] = []
        # Override base task template: ACTION on first line.
        self.task_prompt_template = self._ACTION_FIRST_TEMPLATE

    def _call_llm(self, prompt: str) -> str:  # noqa: D401
        """Real completion path. Replaces the stub mock."""
        out = self._generate.fn(
            prompt,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            seed=_deterministic_seed(prompt) + int(getattr(self, "seed_salt", 0)),
        )
        completion = out.get("text", "")
        lp = out.get("logprob")
        tlp = out.get("token_logprobs")
        # Base class discards prompt/response; we cache them here so act()
        # can record them into step_log for the training-sample buffer.
        self._last_prompt = prompt
        self._last_completion = completion
        self._last_completion_lp = lp
        self._last_token_lp = tlp
        return completion

    def act(self, observation: Observation) -> Action:
        """Overrides base class to record per-step proxies needed by CAPO."""
        self._last_completion_lp = None
        self._last_token_lp = None

        # Delegate to base class which builds prompt, calls `_call_llm`,
        # and parses an Action.
        action = super().act(observation)

        # Entropy proxy: if the LLM backend returned per-token logprobs,
        # compute average negentropy over the first ~16 tokens (the action
        # tag typically falls inside). If not available, fall back to a
        # temperature-based proxy (single scalar).
        ent = _entropy_from_token_logprobs(self._last_token_lp, head=16)
        if ent is None:
            # Fallback proxy: temperature-scaled default. Not ideal but
            # keeps fork selection from being degenerate in ablations
            # where the backend doesn't expose per-token logprobs.
            ent = math.log(max(1, len(ActionType))) * (self._temperature / 1.0)
        self.per_step_entropy.append(float(ent))

        prompt = getattr(self, "_last_prompt", "")
        completion = getattr(self, "_last_completion", "")
        self.step_log.append(
            PolicyStep(
                observation=observation,
                action=action,
                prompt=prompt,
                completion=completion,
                completion_logprob=self._last_completion_lp,
                action_entropy=float(ent),
                step_index=len(self.step_log),
            )
        )
        return action

    def reset(self) -> None:
        super().reset()
        self.per_step_entropy = []
        self.step_log = []


def _entropy_from_token_logprobs(
    token_logprobs: Optional[List[float]],
    head: int = 16,
) -> Optional[float]:
    if not token_logprobs:
        return None
    head_lps = [lp for lp in token_logprobs[:head] if lp is not None and not math.isinf(lp)]
    if not head_lps:
        return None
    # Geometric mean of p = exp(mean(log p)); entropy proxy = -mean(log p).
    return float(-np.mean(head_lps))


def _deterministic_seed(prompt: str) -> int:
    """Derive a deterministic sampling seed from the prompt hash.

    Used so counterfactual branches are reproducible even when sampled
    with temperature > 0.
    """
    import hashlib

    h = hashlib.sha1(prompt.encode("utf-8", errors="ignore")).digest()
    return int.from_bytes(h[:4], "big")


# ----- Concrete generate backends -----


def make_hf_generate(model, tokenizer, device: str = "cuda:0") -> GenerateCall:
    """Wrap HuggingFace model.generate into the GenerateCall protocol."""
    import torch

    def _gen(prompt: str, *, max_tokens: int, temperature: float, seed: int) -> Dict[str, Any]:
        torch.manual_seed(seed)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                return_dict_in_generate=True,
                output_scores=True,
            )
        gen_ids = out.sequences[0, inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        token_logprobs: List[float] = []
        completion_lp = 0.0
        for t, score in zip(gen_ids.tolist(), out.scores):
            logp = torch.log_softmax(score[0], dim=-1)[t].item()
            token_logprobs.append(logp)
            completion_lp += logp
        return {"text": text, "logprob": completion_lp, "token_logprobs": token_logprobs}

    return GenerateCall(fn=_gen)


def make_vllm_generate(rollout: "Any") -> GenerateCall:
    """Wrap a `real_capo.training.vllm_rollout.VllmRollout` into GenerateCall."""
    def _gen(prompt: str, *, max_tokens: int, temperature: float, seed: int) -> Dict[str, Any]:
        from real_capo.training.vllm_rollout import SamplePrompt

        outs = rollout.sample(
            [SamplePrompt(prompt=prompt, sampling_seed=seed)],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {"text": outs[0], "logprob": None, "token_logprobs": None}

    return GenerateCall(fn=_gen)
