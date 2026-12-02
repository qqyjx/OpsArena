#!/usr/bin/env python3
"""P2 CAPO training with real simulator rollouts.

Upgrades P1 by replacing fake outcome scores with `run_episode(env, policy, ...)`
from `real_capo.core.capo_rollout`, and computes the real log-prob of each
chosen action via teacher-forced forward.

Current scope: single-GPU, HF model + LoRA (no vLLM). Phase 2 full run
uses Llama-3.1-8B; this driver accepts any model path from config.

Training objective per Eq. 5 of the paper:
  L = -E[ Â^cf(o_≤t*, a_t*) · log π_θ(a_t* | o_≤t*) ] + β_KL · KL(π || π_ref)

With the advantage already normalized within each batch, we implement the
update as a weighted cross-entropy over the chosen action-completion
tokens, and an explicit KL term against the base model (LoRA-off forward
of the same prompts).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--resume-if-exists", action="store_true")
    ap.add_argument("--curves-path", default="",
                    help="Per-run training-curve file (default: the shared results/p2_curves.json)")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="10 episodes only, for end-to-end plumbing validation",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel

    from real_capo.core.capo_algorithm import (
        CapoConfig,
        normalize_batch_advantages,
    )
    from real_capo.core.capo_rollout import run_episode
    from real_capo.core.llm_policy import GenerateCall, LLMPolicy, make_hf_generate
    from real_capo.core.simulator_wrapper import CheckpointableEnv
    from real_capo.core.opsarena_mini import load_mini_scenarios
    from agents.base import AgentConfig

    seed = int(cfg["trainer"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_path = cfg["trainer"]["model_path"]
    total_eps = 10 if args.smoke else int(cfg["trainer"]["total_episodes"])
    ckpt_every = int(cfg["trainer"].get("checkpoint_every", 50))
    lora_rank = int(cfg["trainer"]["lora_rank"])
    lora_alpha = int(cfg["trainer"]["lora_alpha"])
    lr = float(cfg["trainer"]["learning_rate"])
    train_bs = int(cfg["trainer"].get("train_batch_size", 4))
    kl_coef = float(cfg["trainer"].get("kl_coef", 0.02))
    # v6 fixes. Defaults preserve v5 behavior; v6 config flips these on.
    ent_coef = float(cfg["trainer"].get("ent_coef", 0.0))
    adv_dead_threshold = float(cfg["trainer"].get("adv_dead_threshold", 0.0))
    capo_cfg = CapoConfig(**cfg["capo"])

    print(f"[P2] model={model_path} eps={total_eps} lora_r={lora_rank} smoke={args.smoke}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Multi-GPU sharding for large models (70B+) via device_map="auto".
    # Single-GPU path keeps everything on cuda:0.
    dist_cfg = cfg.get("distributed", {}) or {}
    if int(dist_cfg.get("tensor_parallel", 1)) > 1:
        device_map = "auto"
    else:
        device_map = "cuda:0"
    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
    )
    if dist_cfg.get("gradient_checkpointing", False):
        base.gradient_checkpointing_enable()
        # Required for gradient_checkpointing+LoRA training.
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    latest_adapter = out_dir / "adapter_latest"
    if args.resume_if_exists and latest_adapter.exists():
        model = PeftModel.from_pretrained(base, str(latest_adapter), is_trainable=True)
    else:
        model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()
    model.train()

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
    )

    # Generate backend for the policy uses the current PEFT model.
    generate = make_hf_generate(model, tok, device="cuda:0")
    policy = LLMPolicy(
        generate=generate,
        config=AgentConfig(model_name=model_path),
        temperature=float(cfg.get("rollout", {}).get("temperature", 0.8)),
        max_tokens=int(cfg.get("rollout", {}).get("max_new_tokens", 256)),
    )
    # Pull simulator flags from yaml (v6 anti-reward-hacking). Defaults
    # preserve v4/v5 behavior so a no-change-config still runs identical.
    sim_cfg_yaml = cfg.get("simulator", {}) or {}
    if sim_cfg_yaml:
        from simulator.core import SimulatorConfig as _SC
        sim_config = _SC(
            time_step=float(sim_cfg_yaml.get("time_step", 1.0)),
            max_steps=int(sim_cfg_yaml.get("max_steps", 100)),
            max_time=float(sim_cfg_yaml.get("max_time", 600.0)),
            load_pattern=str(sim_cfg_yaml.get("load_pattern", "constant")),
            base_load=float(sim_cfg_yaml.get("base_load", 0.5)),
            random_seed=sim_cfg_yaml.get("random_seed", 0),
            strict_resolution=bool(sim_cfg_yaml.get("strict_resolution", False)),
            gate_time_bonus_on_diagnose=bool(
                sim_cfg_yaml.get("gate_time_bonus_on_diagnose", False)
            ),
            min_active_actions_for_resolved=int(
                sim_cfg_yaml.get("min_active_actions_for_resolved", 0)
            ),
            legacy_clock_resolution=bool(
                sim_cfg_yaml.get("legacy_clock_resolution", False)
            ),
        )
        env = CheckpointableEnv(config=sim_config)
        print(
            f"[P2] simulator flags strict={sim_config.strict_resolution} "
            f"gate_time={sim_config.gate_time_bonus_on_diagnose} "
            f"min_active={sim_config.min_active_actions_for_resolved}",
            flush=True,
        )
    else:
        env = CheckpointableEnv()
    data_cfg = cfg.get("data", {}) or {}
    if str(data_cfg.get("dataset", "opsarena_mini")) == "opsarena_full":
        scenarios = list(env.scenarios)
    else:
        scenarios = load_mini_scenarios()
    print(f"[P2] scenarios loaded: {len(scenarios)}", flush=True)

    results_path = Path(args.curves_path) if args.curves_path else REPO / "real_capo" / "results" / (
        "p2_smoke_curves.json" if args.smoke else "p2_curves.json"
    )
    # PRESERVE prior curves on resume (was: empty list → resume after reboot
    # wipes all prior progress to a single ep4 stub). Bug surfaced 2026-05-22.
    curves: List[Dict[str, Any]] = []
    if args.resume_if_exists and results_path.exists():
        try:
            prev = json.loads(results_path.read_text())
            curves = prev.get("curves", []) or []
            print(f"[P2] preserved {len(curves)} prior curve entries from {results_path.name}", flush=True)
        except Exception as e:
            print(f"[P2] curves load failed ({e}); starting empty", flush=True)

    t_start = time.time()
    buf: List[Dict[str, Any]] = []
    # Smoke-only: collect per-episode trajectory records in the schema that
    # check_reward_hacking.py consumes (resolved/steps/diag_action_count/
    # predicted_root_cause + difficulty for the easy-only guard).
    from simulator.actions import ActionType as _AT
    smoke_records: List[Dict[str, Any]] = []

    def _difficulty(scn) -> str:
        d = getattr(scn, "difficulty", None)
        if d is None:
            return "medium"
        return str(getattr(d, "value", d)).lower()

    def _true_rc(scn) -> str:
        faults = getattr(scn, "faults", []) or []
        if not faults:
            return ""
        tgt = getattr(faults[0], "target_services", None)
        return str(tgt[0]) if tgt else ""

    for ep in range(total_eps):
        sc = scenarios[ep % len(scenarios)]
        sid = getattr(sc, "scenario_id", None)
        # Rollout must happen in eval mode (no dropout, deterministic).
        model.eval()
        with torch.no_grad():
            ep_result = run_episode(env, policy, scenario_id=sid, cfg=capo_cfg)
        model.train()

        # Collect (prompt, completion, advantage) samples for this episode.
        for f in ep_result.forks:
            step = ep_result.trajectory.steps[f.t_star]
            buf.append({
                "prompt": step.prompt,
                "completion": step.completion,
                "advantage": f.advantage,
            })

        traj_steps = ep_result.trajectory.steps
        diag_count = sum(
            1 for s in traj_steps if s.action.action_type == _AT.DIAGNOSE
        )
        predicted_rc = ""
        for s in traj_steps:
            if s.action.action_type == _AT.DIAGNOSE and s.action.service_id:
                predicted_rc = s.action.service_id
                break
        if args.smoke:
            smoke_records.append({
                "scenario_id": str(sid),
                "difficulty": _difficulty(sc),
                "true_root_cause": _true_rc(sc),
                "resolved": bool(ep_result.trajectory.resolved),
                "steps": len(traj_steps),
                "resolve_step": int(ep_result.trajectory.resolve_step),
                "diag_action_count": int(diag_count),
                "predicted_root_cause": predicted_rc,
                "fix_step_index": int(ep_result.trajectory.fix_step_index),
                "main_score": float(ep_result.main_score),
                "n_forks": len(ep_result.forks),
            })

        print(
            f"[P2] ep {ep+1}/{total_eps} "
            f"steps={len(traj_steps)} "
            f"forks={len(ep_result.forks)} "
            f"diag={diag_count} "
            f"fix_idx={ep_result.trajectory.fix_step_index} "
            f"main_score={ep_result.main_score:.3f} "
            f"resolved={ep_result.trajectory.resolved}",
            flush=True,
        )

        if (ep + 1) % train_bs == 0 and buf:
            # Normalize advantages within the batch.
            from real_capo.core.capo_algorithm import ForkSample

            fs = [
                ForkSample(t_star=0, main_score=0.0, cf_scores=[], advantage=b["advantage"])
                for b in buf
            ]
            normalize_batch_advantages(fs, eps=capo_cfg.eps)
            for b, s in zip(buf, fs):
                b["advantage_norm"] = s.advantage

            # v6 dead-advantage gate. When the batch's main_score collapses
            # to a single value (1-step reward-hack era), normalize_batch
            # produces |adv_norm|≈0 yet the KL term still pushes LoRA toward
            # base — the silent-collapse path that killed v5. Skip the
            # update entirely when the raw batch advantage signal is dead.
            batch_adv_abs_mean = float(
                np.mean([abs(b["advantage"]) for b in buf])
            )
            batch_adv_std = float(np.std([b["advantage"] for b in buf]))
            if adv_dead_threshold > 0.0 and batch_adv_abs_mean < adv_dead_threshold:
                curves.append({
                    "episode": ep + 1,
                    "avg_loss": 0.0,
                    "batch_size_effective": 0,
                    "batch_adv_mean_abs": batch_adv_abs_mean,
                    "batch_adv_std": batch_adv_std,
                    "elapsed_s": time.time() - t_start,
                    "status": "PRESET" if args.smoke else "ACTUAL",
                    "skip_reason": "adv_dead",
                })
                with open(results_path, "w") as f:
                    json.dump({"phase": "P2", "smoke": args.smoke, "curves": curves}, f, indent=2)
                buf = []
                print(f"[P2] ep {ep+1}: skip update (|adv|_mean={batch_adv_abs_mean:.5f} < {adv_dead_threshold})", flush=True)
                # Drop out of the loss block; ckpt logic below still runs.
                continue_loop = True
            else:
                continue_loop = False

            # Loss: advantage-weighted NLL over completion tokens + token-level
            # KL (Schulman k3 estimator, mean over completion tokens) + optional
            # entropy bonus to widen the policy mode and slow collapse.
            total_loss = 0.0
            total_kl_diag = 0.0
            total_ent_diag = 0.0
            valid = 0
            if not continue_loop:
                for b in buf:
                    if not b["completion"]:
                        continue
                    enc_full = tok(b["prompt"] + b["completion"], return_tensors="pt").to(model.device)
                    enc_prompt = tok(b["prompt"], return_tensors="pt").to(model.device)
                    prompt_len = enc_prompt["input_ids"].shape[1]
                    ids = enc_full["input_ids"]
                    if ids.shape[1] <= prompt_len:
                        continue

                    # Forward under LoRA (policy) and under base (reference).
                    out = model(**enc_full)
                    logits = out.logits[:, prompt_len - 1 : -1, :]
                    labels = ids[:, prompt_len:]
                    logp = torch.log_softmax(logits, dim=-1)
                    chosen_lp_tok = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                    chosen_lp = chosen_lp_tok.sum()

                    # Ref log-probs via disabled adapters.
                    try:
                        with model.disable_adapter():
                            with torch.no_grad():
                                ref_out = model(**enc_full)
                        ref_logits = ref_out.logits[:, prompt_len - 1 : -1, :]
                        ref_logp = torch.log_softmax(ref_logits, dim=-1)
                        ref_chosen_tok = ref_logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).detach()
                    except AttributeError:
                        ref_chosen_tok = chosen_lp_tok.detach()

                    # v6 KL fix. Old: `(sum_chosen_lp - sum_ref_lp).abs() * kl_coef`
                    # = sequence-sum log-prob *gap*, unbounded with completion
                    # length, never zero, and dominated everything once |adv|→0.
                    # New: Schulman k3 estimator at the token level —
                    #   k3 = exp(ref - pi) - 1 - (ref - pi)
                    # always ≥ 0, unbiased for KL(pi||ref), and computed as
                    # the mean over completion tokens (not sum), so the
                    # magnitude does not blow up with sequence length.
                    logratio = ref_chosen_tok - chosen_lp_tok  # ref - pi, per token
                    kl_per_token = torch.exp(logratio) - 1.0 - logratio
                    kl = kl_per_token.mean()

                    # Token-level entropy of the policy over the full vocab,
                    # averaged across completion positions. Bonus subtracted
                    # from loss to encourage exploration.
                    probs = logp.exp()
                    ent_per_pos = -(probs * logp).sum(dim=-1)  # [B, T]
                    ent = ent_per_pos.mean()

                    # Advantage-weighted PG + KL regularizer - entropy bonus.
                    adv = float(b["advantage_norm"])
                    pg = -(adv * chosen_lp)
                    loss = pg + kl_coef * kl - ent_coef * ent

                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                    )
                    optim.step()

                    total_loss += float(loss.item())
                    total_kl_diag += float(kl.item())
                    total_ent_diag += float(ent.item())
                    valid += 1

            avg_loss = total_loss / max(1, valid)
            curves.append({
                "episode": ep + 1,
                "avg_loss": avg_loss,
                "batch_size_effective": valid,
                "batch_adv_mean_abs": batch_adv_abs_mean,
                "batch_adv_std": batch_adv_std,
                "kl_mean": total_kl_diag / max(1, valid),
                "ent_mean": total_ent_diag / max(1, valid),
                "elapsed_s": time.time() - t_start,
                "status": "PRESET" if args.smoke else "ACTUAL",
            })
            with open(results_path, "w") as f:
                json.dump({"phase": "P2", "smoke": args.smoke, "curves": curves}, f, indent=2)
            buf = []

        if (ep + 1) % ckpt_every == 0:
            save_dir = out_dir / f"adapter_ep{ep+1}"
            model.save_pretrained(str(save_dir))
            latest = out_dir / "adapter_latest"
            # Handle warmstart case where adapter_latest is a real directory
            # (cp -r from prior adapter_ep*) — plain unlink() would IsADirectoryError.
            if latest.is_symlink():
                latest.unlink()
            elif latest.is_dir():
                import shutil as _sh
                _sh.rmtree(latest)
            elif latest.exists():
                latest.unlink()
            os.symlink(save_dir.name, str(latest))
            (out_dir / "resume.json").write_text(json.dumps({"next_episode": ep + 1}))
            print(f"[P2] checkpoint @ ep {ep+1} -> {save_dir}", flush=True)

    # Final save.
    with open(results_path, "w") as f:
        json.dump({"phase": "P2", "smoke": args.smoke, "curves": curves, "completed_episodes": total_eps}, f, indent=2)
    print(f"[P2] done. curves -> {results_path}", flush=True)

    # Smoke-only: dump a check_reward_hacking.py-compatible eval json so the
    # 4 anti-hack guards can run directly on the smoke trajectories.
    if args.smoke and smoke_records:
        def _rr(diff):
            rs = [r for r in smoke_records if r["difficulty"] == diff]
            return float(sum(r["resolved"] for r in rs) / max(1, len(rs)))
        n = len(smoke_records)
        n_resolved = sum(r["resolved"] for r in smoke_records)
        eval_path = REPO / "real_capo" / "results" / "p2_igshape_smoke_eval.json"
        eval_out = {
            "phase": "P2-smoke-eval",
            "config": args.config,
            "num_scenarios": n,
            "rr_all": float(n_resolved / max(1, n)),
            "rr_easy": _rr("easy"),
            "rr_medium": _rr("medium"),
            "rr_hard": _rr("hard"),
            "n_resolved": int(n_resolved),
            "batch_adv_mean_abs_last": (curves[-1].get("batch_adv_mean_abs", 0.0)
                                        if curves else 0.0),
            "records": smoke_records,
            "status": "PRESET",
        }
        with open(eval_path, "w") as f:
            json.dump(eval_out, f, indent=2)
        print(f"[P2] smoke eval json -> {eval_path}  rr_all={eval_out['rr_all']:.3f} "
              f"resolved={n_resolved}/{n}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
