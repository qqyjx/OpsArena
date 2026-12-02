#!/usr/bin/env python3
"""P3 baseline driver.

Runs ONE of the 6 P3 baselines (ReAct / SFT-Syn / GRPO / RLOO / Agent-R1 / iStar)
through the shared rollout pipeline, with advantage computation swapped to
the baseline's own rule.

Matched-budget contract: all baselines use the same
  - Model backbone (Llama-3.1-8B by default)
  - LoRA config (r=32, alpha=64)
  - Scenario schedule (OpsArena 847, seeds [42,123,456])
  - Total rollouts per episode (1 main + M·K branch = 10 at paper spec)
Only the advantage assignment differs.

Usage:
    python p3_driver.py --config real_capo/configs/p3_baseline.yaml \
        --baseline grpo --output-dir real_capo/checkpoints/p3_grpo
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]

_SHUTDOWN = {"flag": False}


def _install_sigterm_handler():
    """Set a soft-shutdown flag on SIGTERM/SIGINT so the training loop can
    save checkpoint at the next episode boundary."""
    def _handler(sig, frame):
        _SHUTDOWN["flag"] = True
        sys.stderr.write(f"\n[P3] caught signal {sig}; will save and exit at next ep boundary\n")
        sys.stderr.flush()
    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def assign_advantages(baseline_name: str, ep_result, cfg) -> List[Dict[str, Any]]:
    """Map episode result to (prompt, completion, advantage) triples per baseline."""
    from real_capo.core.capo_algorithm import outcome_score

    samples: List[Dict[str, Any]] = []

    if baseline_name == "grpo":
        # Group-relative within a batch of rollouts sharing start state:
        # rewards from all branches + main, advantage = r - mean(r).
        scores = [ep_result.main_score] + [
            s for f in ep_result.forks for s in f.cf_scores
        ]
        mu = float(np.mean(scores))
        # Main trajectory token — use the full trajectory's first step as anchor
        # (simpler: use fork points as anchors, like CAPO but with GRPO advantage).
        for f in ep_result.forks:
            step = ep_result.trajectory.steps[f.t_star]
            samples.append({
                "prompt": step.prompt,
                "completion": step.completion,
                "advantage": ep_result.main_score - mu,
            })

    elif baseline_name == "rloo":
        for f in ep_result.forks:
            step = ep_result.trajectory.steps[f.t_star]
            group = [ep_result.main_score] + list(f.cf_scores)
            if len(group) < 2:
                continue
            total = sum(group)
            loo_mean = (total - ep_result.main_score) / (len(group) - 1)
            samples.append({
                "prompt": step.prompt,
                "completion": step.completion,
                "advantage": ep_result.main_score - loo_mean,
            })

    elif baseline_name == "agent_r1":
        # Agent-R1: trajectory-level reward MINUS running baseline.
        # 2026-05-24 fix (R28): pure traj_r left advantage=0 when main_score=0
        # → zero gradient deadlock on v6 hardened sim. Williams (1992) running
        # baseline restores non-zero advantage even under sparse outcome reward:
        #   adv = traj_r - b_t,   b_t = 0.9·b_{t-1} + 0.1·traj_r
        # baseline lives in cfg dict, persists across eps within driver process.
        traj_r = float(ep_result.main_score)
        baseline = float(cfg.get("agent_r1_running_baseline", 0.0))
        adv = traj_r - baseline
        for step in ep_result.trajectory.steps:
            samples.append({
                "prompt": step.prompt,
                "completion": step.completion,
                "advantage": adv,
            })
        cfg["agent_r1_running_baseline"] = 0.9 * baseline + 0.1 * traj_r

    elif baseline_name == "istar":
        # iStar: intrinsic (obs-delta) + extrinsic (outcome reward).
        # 2026-05-24 fix (R28): pure z-normalized obs_delta was decoupled from
        # fault resolve — agent learned to maximize obs change, not solve. Add
        # outcome head with λ=0.5:  adv = znorm(obs_delta) + λ · main_score
        # When main_score=0 the intrinsic still drives exploration; when >0 it
        # pushes the policy toward resolution.
        steps = ep_result.trajectory.steps
        extrinsic = float(ep_result.main_score)
        LAM_EXTRINSIC = float(cfg.get("istar_extrinsic_weight", 0.5))
        for i in range(len(steps) - 1):
            delta = _obs_delta(steps[i].observation, steps[i + 1].observation)
            samples.append({
                "prompt": steps[i].prompt,
                "completion": steps[i].completion,
                "advantage": delta,
            })
        if samples:
            advs = np.array([s["advantage"] for s in samples], dtype=np.float64)
            mu, sig = advs.mean(), advs.std() + 1e-6
            for s in samples:
                s["advantage"] = float((s["advantage"] - mu) / sig) + LAM_EXTRINSIC * extrinsic

    elif baseline_name == "react":
        return []  # no training

    elif baseline_name == "sft_syn":
        # SFT on rule-based teacher's action at each step (if available).
        for step in ep_result.trajectory.steps:
            samples.append({
                "prompt": step.prompt,
                "completion": step.completion,
                "advantage": 1.0,  # SFT uses cross-entropy unweighted
            })

    return samples


def assign_advantages_gigpo(group_results, cfg) -> List[Dict[str, Any]]:
    """GiGPO (Feng et al., 2025, arXiv:2505.10978) adapted to OpsArena.

    Two-level group advantages over a group of G complete trajectories rolled
    from the SAME scenario reset:
      * Episode level (macro): GRPO-style z-advantage of each trajectory's
        total outcome score within the group.
      * Step level (micro): anchor states — observations that recur across
        trajectories in the group (keyed on the rendered observation text).
        Each occurrence carries the discounted return-to-go from that step;
        occurrences are z-scored within their anchor group. Anchor groups of
        size 1 contribute zero step advantage.
    Total per-step advantage = A^E + omega * A^S (paper defaults omega=1.0,
    gamma=0.95). Sparse-outcome adaptation: with terminal-only score R and a
    T-step trajectory, return-to-go at step t is gamma^(T-1-t) * R.
    """
    import collections as _c

    g = cfg.get("gigpo", {}) or {}
    gamma = float(g.get("gamma", 0.95))
    omega = float(g.get("omega", 1.0))

    R = np.array([float(r.main_score) for r in group_results], dtype=np.float64)
    a_ep = (R - R.mean()) / (R.std() + 1e-6)

    anchors: Dict[str, list] = _c.defaultdict(list)
    for i, res in enumerate(group_results):
        steps = res.trajectory.steps
        T = len(steps)
        for t, st in enumerate(steps):
            obs = st.observation
            try:
                key = obs.to_text()
            except AttributeError:
                key = str(obs)
            g_t = (gamma ** max(0, T - 1 - t)) * float(res.main_score)
            anchors[key].append((i, t, g_t))

    a_step: Dict[tuple, float] = {}
    n_anchor_groups = 0
    for occ in anchors.values():
        if len(occ) < 2:
            continue
        n_anchor_groups += 1
        vals = np.array([o[2] for o in occ], dtype=np.float64)
        mu, sd = vals.mean(), vals.std() + 1e-6
        for (i, t, g_t) in occ:
            a_step[(i, t)] = float((g_t - mu) / sd)

    samples: List[Dict[str, Any]] = []
    for i, res in enumerate(group_results):
        for t, st in enumerate(res.trajectory.steps):
            samples.append({
                "prompt": st.prompt,
                "completion": st.completion,
                "advantage": float(a_ep[i]) + omega * a_step.get((i, t), 0.0),
            })
    # Stash diagnostics for the curves log.
    cfg["_gigpo_last_n_anchor_groups"] = n_anchor_groups
    return samples


def _obs_delta(o1, o2) -> float:
    m1 = getattr(o1, "metrics", {}) or {}
    m2 = getattr(o2, "metrics", {}) or {}
    keys = set(m1.keys()) | set(m2.keys())
    total = 0.0
    for k in keys:
        d = m1.get(k, {}) or {}
        d2 = m2.get(k, {}) or {}
        for mk in set(d.keys()) | set(d2.keys()):
            v1 = float(d.get(mk, 0.0) or 0.0)
            v2 = float(d2.get(mk, 0.0) or 0.0)
            total += (v2 - v1) ** 2
    return float(np.sqrt(total))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--baseline", required=True,
                    choices=["react", "sft_syn", "grpo", "rloo", "agent_r1", "istar", "gigpo"])
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume-if-exists", action="store_true")
    ap.add_argument("--run-tag", default="",
                    help="suffix for the curves filename, e.g. _fix — keeps a "
                         "restarted run from overwriting the previous run's "
                         "curves (the 2026-07-24 GiGPO collapse evidence)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel

    from real_capo.core.capo_algorithm import CapoConfig
    from real_capo.core.capo_rollout import run_episode
    from real_capo.core.llm_policy import GenerateCall, LLMPolicy, make_hf_generate
    from real_capo.core.simulator_wrapper import CheckpointableEnv
    from real_capo.core.opsarena_mini import load_mini_scenarios
    from agents.base import AgentConfig

    _install_sigterm_handler()
    seed = int(cfg["trainer"]["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    total_eps = 10 if args.smoke else int(cfg["trainer"]["total_episodes"])
    lora_rank = int(cfg["trainer"]["lora_rank"])
    lora_alpha = int(cfg["trainer"]["lora_alpha"])
    lr = float(cfg["trainer"]["learning_rate"])
    train_bs = int(cfg["trainer"].get("train_batch_size", 2))
    ckpt_every = int(cfg["trainer"].get("checkpoint_every", 50))
    capo_cfg = CapoConfig(**cfg["capo"])
    model_path = cfg["trainer"]["model_path"]

    print(f"[P3-{args.baseline}] total_eps={total_eps} model={model_path}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True,
    )

    if args.baseline == "react":
        model = base  # frozen, no training
        optim = None
        print("[P3-react] inference-only, no optimizer", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=lora_rank, lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        )
        latest = out_dir / "adapter_latest"
        if args.resume_if_exists and latest.exists():
            model = PeftModel.from_pretrained(base, str(latest), is_trainable=True)
        else:
            model = get_peft_model(base, lora_cfg)
        model.print_trainable_parameters()
        model.train()
        optim = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.95)
        )

    # Read start_ep from resume.json so episode counter continues correctly
    # (without this, after restart ep counter resets to 0 even though LoRA
    # weights resume — wastes the scenario-iteration accounting and over-trains).
    start_ep = 0
    resume_file = out_dir / "resume.json"
    if args.resume_if_exists and resume_file.exists():
        try:
            start_ep = int(json.loads(resume_file.read_text()).get("next_episode", 0))
            print(f"[P3-{args.baseline}] resuming from ep {start_ep}", flush=True)
        except Exception as e:
            print(f"[P3-{args.baseline}] resume.json parse failed ({e}); starting from 0", flush=True)

    generate = make_hf_generate(model, tok, device="cuda:0")
    # Cold-start temperature ramp: 1.5 → 0.8 over cold_start_ep_threshold eps
    # (encourages exploration when LoRA initialized from base / collapsed state).
    base_temp = float(cfg.get("rollout", {}).get("temperature", 0.8))
    cold_temp = float(cfg.get("rollout", {}).get("cold_start_temperature", 1.5))
    policy = LLMPolicy(
        generate=generate, config=AgentConfig(model_name=model_path),
        temperature=cold_temp,  # ramped down each ep inside training loop
        max_tokens=int(cfg.get("rollout", {}).get("max_new_tokens", 256)),
    )
    # Propagate v6 simulator flags (strict_resolution, gate_time_bonus,
    # min_active_actions). Baselines MUST share the same simulator with CAPO
    # for a fair v6 SOTA comparison; otherwise CAPO trains on a hardened
    # reward landscape while baselines train on the old hackable one.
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
            f"[P3-{args.baseline}] simulator flags strict={sim_config.strict_resolution} "
            f"gate_time={sim_config.gate_time_bonus_on_diagnose} "
            f"min_active={sim_config.min_active_actions_for_resolved}",
            flush=True,
        )
    else:
        env = CheckpointableEnv()
    scenarios = load_mini_scenarios() if args.smoke else [s for s in env.scenarios]

    results_path = REPO / "real_capo" / "results" / f"p3_{args.baseline}{args.run_tag}_{'smoke_' if args.smoke else ''}curves.json"
    # PRESERVE previous curves on resume (was: empty list → resume overwrites
    # prior data with stub). Bug surfaced 2026-05-22 after a machine reboot wiped
    # RLOO curves.json to 87-byte stub despite ep300 ckpt intact.
    curves: List[Dict[str, Any]] = []
    if args.resume_if_exists and results_path.exists():
        try:
            prev = json.loads(results_path.read_text())
            curves = prev.get("curves", []) or []
            print(f"[P3-{args.baseline}] preserved {len(curves)} prior curve entries from {results_path.name}", flush=True)
        except Exception as e:
            print(f"[P3-{args.baseline}] curves load failed ({e}); starting empty", flush=True)
    t_start = time.time()
    buf: List[Dict[str, Any]] = []

    # Cold-start exploration: baselines warmstarted from broken-sim LoRA collapse
    # to NOOP policy → main_score=0 → advantage=0 → zero gradient deadlock.
    # Fresh-start v5 needs (a) higher LLM temperature, (b) entropy bonus in loss.
    # See PAPER_EDITS E10 (2026-05-23): fresh-from-base + exploration boost.
    exploration_ent_coef = float(cfg.get("rollout", {}).get("entropy_coef", 0.05))
    cold_start_ep_threshold = int(cfg.get("rollout", {}).get("cold_start_ep_threshold", 50))

    # --- 2026-07-24 collapse fixes (DIAGNOSIS_gigpo_20260724.md) -------------
    # The first GiGPO run collapsed at ep9: sparse outcome reward -> all-zero
    # group -> advantage identically 0 -> the entropy bonus became the sole
    # gradient and drove the policy to max token entropy (avg_loss pinned at
    # -ent_w*ln|V|), an absorbing state. The configured kl_coef was never
    # applied. The three fixes below are OFF by default so every previously
    # released baseline run reproduces bit-for-bit from this file; the restart
    # config (p3_gigpo_v6_fix.yaml) turns them on.
    kl_anchor = bool(cfg["trainer"].get("kl_anchor", False))          # F2
    kl_coef = float(cfg["trainer"].get("kl_coef", 0.0))
    zero_adv_skip = bool(cfg["trainer"].get("zero_adv_skip", False))  # F1
    ent_gate_on_adv = bool(cfg["trainer"].get("entropy_gate_on_adv", False))  # F3
    if kl_anchor and args.baseline == "react":
        kl_anchor = False  # no adapter to disable on a frozen base model
    if kl_anchor or zero_adv_skip or ent_gate_on_adv:
        print(f"[P3-{args.baseline}] collapse fixes: kl_anchor={kl_anchor} "
              f"(coef={kl_coef}) zero_adv_skip={zero_adv_skip} "
              f"entropy_gate_on_adv={ent_gate_on_adv}", flush=True)

    for ep in range(start_ep, total_eps):
        if _SHUTDOWN["flag"]:
            print(f"[P3-{args.baseline}] graceful shutdown @ ep {ep}", flush=True)
            if optim is not None:
                save_dir = out_dir / f"adapter_ep{ep}"
                save_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(save_dir))
                latest = out_dir / "adapter_latest"
                # Handle three cases: symlink (unlink), real dir (rmtree
                # — this happens when warmstart cp -r created adapter_latest
                # as a directory copy of an earlier adapter_ep*), or absent.
                if latest.is_symlink():
                    latest.unlink()
                elif latest.is_dir():
                    import shutil as _sh
                    _sh.rmtree(latest)
                elif latest.exists():
                    latest.unlink()
                os.symlink(save_dir.name, str(latest))
                (out_dir / "resume.json").write_text(json.dumps({"next_episode": ep}))
            with open(results_path, "w") as f:
                json.dump({"baseline": args.baseline, "smoke": args.smoke,
                           "curves": curves, "completed_episodes": ep,
                           "graceful_shutdown_at": ep}, f, indent=2)
            return 0
        sc = scenarios[ep % len(scenarios)]
        sid = getattr(sc, "scenario_id", None)
        # Linear temperature anneal: cold_temp → base_temp over threshold eps.
        if ep < cold_start_ep_threshold:
            policy.temperature = cold_temp + (base_temp - cold_temp) * (ep / max(1, cold_start_ep_threshold))
        else:
            policy.temperature = base_temp
        model.eval()
        if args.baseline == "gigpo":
            # GiGPO: G independent complete trajectories from the same
            # scenario reset (no forks; capo M=0/K=0 in the gigpo config).
            G = int((cfg.get("gigpo", {}) or {}).get("group_size", 3))
            per_rollout_seed = bool((cfg.get("gigpo", {}) or {}).get("per_rollout_seed", False))
            group_results = []
            with torch.no_grad():
                for _g in range(G):
                    if per_rollout_seed:
                        # Without this every member of the group is the same
                        # trajectory (prompt-derived sampling seed), so the
                        # z-scored advantages vanish. Deterministic in
                        # (episode, member): the run still replays exactly.
                        policy.seed_salt = (ep + 1) * 1000 + _g
                    group_results.append(run_episode(env, policy, scenario_id=sid, cfg=capo_cfg))
            if per_rollout_seed:
                policy.seed_salt = 0
            if optim is not None:
                model.train()
            new_samples = assign_advantages_gigpo(group_results, cfg)
            ep_score = float(np.mean([r.main_score for r in group_results]))
            nonzero = sum(1 for r in group_results if float(r.main_score) > 0.0)
            buf.extend(new_samples)
            print(f"[P3-gigpo] ep {ep+1}/{total_eps} group_mean_score={ep_score:.3f} "
                  f"group_nonzero={nonzero}/{len(group_results)} "
                  f"anchor_groups={cfg.get('_gigpo_last_n_anchor_groups', 0)} "
                  f"samples={len(new_samples)}", flush=True)
        else:
            with torch.no_grad():
                ep_result = run_episode(env, policy, scenario_id=sid, cfg=capo_cfg)
            if optim is not None:
                model.train()

            new_samples = assign_advantages(args.baseline, ep_result, cfg)
            buf.extend(new_samples)
            print(f"[P3-{args.baseline}] ep {ep+1}/{total_eps} "
                  f"main_score={ep_result.main_score:.3f} samples={len(new_samples)}", flush=True)

        if optim is not None and (ep + 1) % train_bs == 0 and buf:
            total_loss = 0.0
            valid = 0
            skipped_zero_adv = 0
            ent_sum = 0.0
            kl_sum = 0.0
            batch_adv = np.array([float(s["advantage"]) for s in buf], dtype=np.float64)
            batch_adv_std = float(batch_adv.std()) if batch_adv.size else 0.0
            batch_adv_absmean = float(np.abs(batch_adv).mean()) if batch_adv.size else 0.0
            # F3: with no spread in the batch advantage there is no policy-gradient
            # signal, so the entropy term would be the only gradient — the exact
            # mechanism that produced the ep9 collapse. Withhold it instead.
            ent_muted = ent_gate_on_adv and batch_adv_std < 1e-6
            for s in buf:
                if not s["completion"]:
                    continue
                if (zero_adv_skip and args.baseline != "sft_syn"
                        and abs(float(s["advantage"])) < 1e-8):
                    # F1: no reward signal on this sample — freeze rather than
                    # let the auxiliary terms drift the policy.
                    skipped_zero_adv += 1
                    continue
                enc_full = tok(s["prompt"] + s["completion"], return_tensors="pt").to(model.device)
                enc_p = tok(s["prompt"], return_tensors="pt").to(model.device)
                p_len = enc_p["input_ids"].shape[1]
                if enc_full["input_ids"].shape[1] <= p_len:
                    continue
                out = model(**enc_full)
                logits = out.logits[:, p_len - 1 : -1, :]
                labels = enc_full["input_ids"][:, p_len:]
                logp = torch.log_softmax(logits, dim=-1)
                chosen_lp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum()

                if args.baseline == "sft_syn":
                    loss = -chosen_lp  # pure NLL
                else:
                    # Entropy bonus prevents zero-gradient when advantage=0
                    # (cold-start NOOP collapse). Coef anneals: full bonus
                    # during first cold_start_ep_threshold eps, then half.
                    probs = logp.exp()
                    token_ent = -(probs * logp).sum(-1).mean()  # mean over tokens
                    ent_w = exploration_ent_coef if ep < cold_start_ep_threshold else exploration_ent_coef * 0.5
                    if ent_muted:
                        ent_w = 0.0
                    loss = -(float(s["advantage"]) * chosen_lp) - ent_w * token_ent
                    ent_sum += float(token_ent.item())
                    if kl_anchor and kl_coef > 0.0:
                        # F2: KL-to-reference anchor on the completion tokens.
                        # Reference = the same weights with the LoRA adapter
                        # disabled, i.e. the base model. Schulman k3 estimator
                        # (unbiased, always >= 0, length-independent because it
                        # is a token mean) — a sequence-sum surrogate is what
                        # R28/lesson 17 already banned in this codebase.
                        with torch.no_grad():
                            with model.disable_adapter():
                                ref_logits = model(**enc_full).logits[:, p_len - 1 : -1, :]
                            ref_lp = torch.log_softmax(ref_logits, dim=-1).gather(
                                -1, labels.unsqueeze(-1)
                            ).squeeze(-1)
                        pi_lp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                        logratio = ref_lp - pi_lp
                        k3 = (torch.exp(logratio) - logratio - 1.0).mean()
                        loss = loss + kl_coef * k3
                        kl_sum += float(k3.item())

                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optim.step()
                total_loss += float(loss.item())
                valid += 1

            entry = {
                "episode": ep + 1,
                "baseline": args.baseline,
                "avg_loss": total_loss / max(1, valid),
                "batch_size_effective": valid,
                "elapsed_s": time.time() - t_start,
                "status": "PRESET" if args.smoke else "ACTUAL",
            }
            if kl_anchor or zero_adv_skip or ent_gate_on_adv:
                # F5: the ep9 latch was invisible in the old three-field entry.
                # These make it detectable at a glance (and by the gate script).
                entry.update({
                    "adv_std": batch_adv_std,
                    "adv_absmean": batch_adv_absmean,
                    "skipped_zero_adv": skipped_zero_adv,
                    "entropy_muted": bool(ent_muted),
                    "mean_token_entropy": (ent_sum / valid) if valid else None,
                    "mean_kl_to_ref": (kl_sum / valid) if (valid and kl_anchor) else None,
                })
            curves.append(entry)
            with open(results_path, "w") as f:
                json.dump({"baseline": args.baseline, "smoke": args.smoke, "curves": curves}, f, indent=2)
            buf = []

        if optim is not None and (ep + 1) % ckpt_every == 0:
            save_dir = out_dir / f"adapter_ep{ep+1}"
            model.save_pretrained(str(save_dir))
            latest = out_dir / "adapter_latest"
            # Warmstart cp -r creates adapter_latest as a real directory;
            # naive unlink() raises IsADirectoryError. Handle both.
            if latest.is_symlink():
                latest.unlink()
            elif latest.is_dir():
                import shutil as _sh
                _sh.rmtree(latest)
            elif latest.exists():
                latest.unlink()
            os.symlink(save_dir.name, str(latest))
            (out_dir / "resume.json").write_text(json.dumps({"next_episode": ep + 1}))
            print(f"[P3-{args.baseline}] checkpoint @ ep {ep+1} -> {save_dir}", flush=True)

    with open(results_path, "w") as f:
        json.dump({"baseline": args.baseline, "smoke": args.smoke, "curves": curves,
                   "completed_episodes": total_eps}, f, indent=2)
    print(f"[P3-{args.baseline}] done. curves -> {results_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
