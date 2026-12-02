"""vLLM rollout client for CAPO.

Wraps an offline `vllm.LLM` handle for deterministic batched sampling.
Used for:
  - Main trajectory rollouts (actor policy)
  - Counterfactual branch rollouts (same policy, different seeded samples)

Deterministic sampling notes:
  - We pin `SamplingParams.seed` per branch so CF rollouts are reproducible.
  - Temperature > 0 for exploration; at eval time callers pass temperature=0.
  - For LoRA-adapted training, vLLM loads the base model once and swaps LoRA
    adapters via `LoRAAdapter` requests.

The actual `vllm` import is lazy so this module can be `import`-tested on
machines without GPU (P0 smoke tests).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RolloutConfig:
    model_path: str
    tensor_parallel: int = 1
    gpu_memory_utilization: float = 0.7
    max_model_len: int = 4096
    dtype: str = "bfloat16"
    enable_lora: bool = True
    max_lora_rank: int = 64
    max_loras: int = 2
    swap_space_gb: int = 0
    enforce_eager: bool = False
    seed: int = 42


@dataclass
class SamplePrompt:
    prompt: str
    sampling_seed: int = 0
    stop: List[str] = field(default_factory=list)


class VllmRollout:
    """Lightweight wrapper around `vllm.LLM` for synchronous batched sampling."""

    def __init__(self, cfg: RolloutConfig):
        self.cfg = cfg
        self._llm: Any = None
        self._active_lora: Optional[str] = None

    def load(self) -> None:
        """Eager-load the model. Separate from __init__ so P0 smoke can check
        imports without spending GPU memory."""
        from vllm import LLM  # lazy import

        self._llm = LLM(
            model=self.cfg.model_path,
            tensor_parallel_size=self.cfg.tensor_parallel,
            gpu_memory_utilization=self.cfg.gpu_memory_utilization,
            max_model_len=self.cfg.max_model_len,
            dtype=self.cfg.dtype,
            enable_lora=self.cfg.enable_lora,
            max_lora_rank=self.cfg.max_lora_rank,
            max_loras=self.cfg.max_loras,
            swap_space=self.cfg.swap_space_gb,
            enforce_eager=self.cfg.enforce_eager,
            seed=self.cfg.seed,
        )

    def set_lora_adapter(self, adapter_path: str, adapter_id: int = 1) -> None:
        """Swap LoRA adapter. Called between CAPO training iterations."""
        from vllm.lora.request import LoRARequest  # lazy

        self._active_lora = adapter_path
        # vLLM v0.7.3 attaches LoRA per-request; stored here for sampling calls.
        self._lora_request = LoRARequest("capo_adapter", adapter_id, adapter_path)

    def sample(
        self,
        prompts: List[SamplePrompt],
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_tokens: int = 512,
    ) -> List[str]:
        """Batched sampling. Returns one completion per prompt."""
        if self._llm is None:
            raise RuntimeError("Call load() before sample()")
        from vllm import SamplingParams  # lazy

        params = [
            SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=p.sampling_seed,
                stop=p.stop or None,
            )
            for p in prompts
        ]
        kwargs: Dict[str, Any] = {}
        if self._active_lora is not None:
            kwargs["lora_request"] = self._lora_request
        outs = self._llm.generate(
            prompts=[p.prompt for p in prompts],
            sampling_params=params,
            **kwargs,
        )
        return [o.outputs[0].text for o in outs]

    def compute_log_probs(self, prompt: str, completion: str) -> float:
        """Teacher-forced log-likelihood of a completion given prompt.

        Needed for CAPO loss (Eq. 5) when we later compute log π(a | o).
        For LoRA training we instead use the verl workers' own log-prob
        path; this method exists mainly for evaluation and ablation.
        """
        if self._llm is None:
            raise RuntimeError("Call load() before compute_log_probs()")
        from vllm import SamplingParams

        full = prompt + completion
        params = SamplingParams(
            max_tokens=1,
            prompt_logprobs=1,
            temperature=0.0,
        )
        out = self._llm.generate([full], [params])[0]
        lps = out.prompt_logprobs or []
        # Sum log-probs over completion tokens (tokenizer-dependent slicing
        # is handled upstream; this is a loose approximation).
        total = 0.0
        for step in lps[-len(completion) :]:
            if step is None:
                continue
            total += max((lp.logprob for lp in step.values()), default=0.0)
        return total
