#!/usr/bin/env python3
"""RQ2 evaluation: empirical advantage-IG correlation (Theorem 1 validation).

Loads a trained LoRA adapter, rolls out N episodes with the same M/K
configuration as training, and at each fork point computes both:
  - Counterfactual advantage A^cf (per Eq. 4)
  - Empirical information gain ΔIG (per ig_validation.py helper)

Outputs Pearson correlation pooled and per-action-type. Paper Theorem 1
predicts ρ > 0.7 on diagnostic actions, ρ > 0.5 pooled.

Usage:
    python rq2_eval.py \
        --adapter real_capo/checkpoints/p2_full/adapter_latest \
        --num-episodes 50 \
        --output real_capo/results/rq2_correlation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True,
                    help="Path to LoRA adapter (e.g. real_capo/checkpoints/p2_full/adapter_latest)")
    ap.add_argument("--model-path", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--num-episodes", type=int, default=50)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"[RQ2] adapter={args.adapter} model={args.model_path} N={args.num_episodes}", flush=True)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from real_capo.core.capo_algorithm import CapoConfig
    from real_capo.core.capo_rollout import run_episode
    from real_capo.core.llm_policy import GenerateCall, LLMPolicy, make_hf_generate
    from real_capo.core.simulator_wrapper import CheckpointableEnv
    from real_capo.core.ig_validation import (
        PosteriorState, default_alert_likelihood, information_gain_between,
        update_posterior, uniform_prior, compute_ig_advantage_pairs,
    )
    from real_capo.core.opsarena_mini import load_mini_scenarios
    from agents.base import AgentConfig
    from simulator.faults import FaultType

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16,
        device_map="cuda:0", trust_remote_code=True,
    )
    if Path(args.adapter).exists():
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
        print(f"[RQ2] LoRA adapter loaded", flush=True)
    else:
        print(f"[RQ2] WARN: adapter not found at {args.adapter}, evaluating base model", flush=True)
        model = base
    model.eval()

    generate = make_hf_generate(model, tok, device="cuda:0")
    policy = LLMPolicy(generate=generate, config=AgentConfig(model_name=args.model_path),
                      temperature=0.5, max_tokens=80)

    env = CheckpointableEnv()
    capo_cfg = CapoConfig(M=3, K=3, t_max_steps=20)
    scenarios = list(env.scenarios)

    records: List[Dict[str, Any]] = []
    candidate_faults = [ft.value for ft in FaultType]

    t0 = time.time()
    for ep in range(args.num_episodes):
        sc = scenarios[ep % len(scenarios)]
        sid = getattr(sc, "scenario_id", None)
        with torch.no_grad():
            er = run_episode(env, policy, scenario_id=sid, cfg=capo_cfg)

        # Reconstruct posterior trace along the main trajectory.
        post = uniform_prior(candidate_faults)
        per_step_post: List[PosteriorState] = [post]
        for s in er.trajectory.steps:
            post = update_posterior(post, s.observation, default_alert_likelihood)
            per_step_post.append(post)

        # For each fork, compute (advantage, IG of taken action).
        for f in er.forks:
            t = f.t_star
            if t + 1 >= len(per_step_post):
                continue
            ig = information_gain_between(per_step_post[t], per_step_post[t + 1])
            atype = er.trajectory.steps[t].action.action_type.value
            records.append({
                "ep": ep,
                "t_star": t,
                "action_type": atype,
                "advantage": float(f.advantage),
                "delta_ig": float(ig),
            })

        if (ep + 1) % 10 == 0:
            print(f"[RQ2] ep {ep+1}/{args.num_episodes} | records={len(records)} | "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    summary = compute_ig_advantage_pairs(records)
    out = {
        "phase": "RQ2",
        "adapter": args.adapter,
        "num_episodes": args.num_episodes,
        "num_records": len(records),
        "pearson_pooled": summary["pearson_pooled"],
        "pearson_per_type": summary["pearson_per_type"],
        "records_sample": records[:200],  # keep first 200 for inspection
        "status": "ACTUAL",
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[RQ2] pooled ρ={summary['pearson_pooled']:.3f} | "
          f"per-type={summary['pearson_per_type']} | "
          f"-> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
