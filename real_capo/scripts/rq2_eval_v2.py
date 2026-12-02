#!/usr/bin/env python3
"""RQ2 v2 — CORRECTED Theorem-1 validation via DIAGNOSE-aware root-cause IG.

Why v1/old failed: the metric-based posterior (ig_validation.default_alert_likelihood)
only reads observation.metrics, but DIAGNOSE has NO side effect (actions.py:411) —
it doesn't change metrics, it *reveals* the diagnosed service's fault state. So the
old ΔIG was ~98.5% the trajectory clock and identical across actions → rho~0.

Correct model (this file): a root-cause posterior over the scenario's SERVICES.
A DIAGNOSE(X) reveals whether X is faulty (service.active_faults>0); that reveal
sharpens the posterior over which service is the root cause → IG>0. Non-DIAGNOSE
actions carry no diagnostic reveal → IG≈0 (their value is the V_rem/remediation term,
the OTHER half of Theorem 1, not IG). At each fork we form the Eq.4-style contrast
  ΔIG(a) = IG(a) − mean_{a' in {taken}∪K}[IG(a')]
and correlate ΔIG(taken) against the pure A^cf = cf_term. This is exactly
Theorem 1's cross-action IG contrast on the DIAGNOSE slice.

Usage (smoke first): python rq2_eval_v2.py --adapter <strict v6 ckpt> --num-episodes 3 --smoke --output ...
"""
from __future__ import annotations
import argparse, json, sys, time, collections
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
import numpy as np  # noqa: E402

# Generative model for the root-cause reveal likelihood.
#   diagnosing X and finding it FAULTY:   P=0.9 if X is the root cause, 0.30 otherwise (cascade/deps)
#   diagnosing X and finding it CLEAN:     P=0.1 if X is the root cause, 0.70 otherwise
_P_FAULTY_IF_ROOT, _P_FAULTY_IF_NOT = 0.9, 0.30


def _rootcause_logp(candidates: List[str], reveals: Dict[str, bool]) -> np.ndarray:
    """Unnormalized log-posterior over which service is the root cause, given
    a dict of {service_id: is_faulty} reveals from DIAGNOSE actions so far."""
    lp = np.zeros(len(candidates), dtype=np.float64)
    for i, s in enumerate(candidates):
        for x, faulty in reveals.items():
            if x == s:
                lp[i] += np.log(_P_FAULTY_IF_ROOT if faulty else (1 - _P_FAULTY_IF_ROOT))
            else:
                lp[i] += np.log(_P_FAULTY_IF_NOT if faulty else (1 - _P_FAULTY_IF_NOT))
    lp -= lp.max()
    return lp


def _entropy(lp: np.ndarray) -> float:
    p = np.exp(lp); p = p / p.sum()
    return float(-np.sum(p * np.log(p + 1e-12)))


def _ig_of_reveal(candidates, reveals_before, svc, faulty) -> float:
    """IG of newly revealing `svc` is `faulty` on top of reveals_before."""
    if svc in reveals_before:
        return 0.0  # already known → no new information
    h0 = _entropy(_rootcause_logp(candidates, reveals_before))
    r2 = dict(reveals_before); r2[svc] = faulty
    h1 = _entropy(_rootcause_logp(candidates, r2))
    return h0 - h1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model-path", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--num-episodes", type=int, default=50)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke and args.num_episodes > 5:
        args.num_episodes = 3
    print(f"[RQ2v2] adapter={args.adapter} N={args.num_episodes} smoke={args.smoke}", flush=True)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from real_capo.core.capo_algorithm import CapoConfig
    from real_capo.core.capo_rollout import run_episode, sample_alternate_actions
    from real_capo.core.llm_policy import LLMPolicy, make_hf_generate
    from real_capo.core.simulator_wrapper import CheckpointableEnv
    from agents.base import AgentConfig
    from simulator.actions import ActionType

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False) if Path(args.adapter).exists() else base
    model.eval()
    generate = make_hf_generate(model, tok, device="cuda:0")
    policy = LLMPolicy(generate=generate, config=AgentConfig(model_name=args.model_path),
                       temperature=0.5, max_tokens=80)
    env = CheckpointableEnv()
    cfg = CapoConfig(M=3, K=3, t_max_steps=20)   # pure A^cf (shaping/broadcast default 0)
    scenarios = list(env.scenarios)

    def svc_faulty(svc_id) -> bool:
        s = env._env.simulator.services.get(svc_id)
        return bool(s and len(getattr(s, "active_faults", []) or []) > 0)

    records: List[Dict[str, Any]] = []
    t0 = time.time()
    for ep in range(args.num_episodes):
        sc = scenarios[ep % len(scenarios)]
        sid = getattr(sc, "scenario_id", None)
        with torch.no_grad():
            er = run_episode(env, policy, scenario_id=sid, cfg=cfg)
        steps = er.trajectory.steps
        ckpts = er.trajectory.checkpoints
        candidates = list(env._env.simulator.services.keys())
        if len(candidates) < 2:
            continue

        # Reveals the agent has accumulated from DIAGNOSEs BEFORE each step,
        # reconstructed along the main trajectory using each step's checkpoint.
        reveals_at: List[Dict[str, bool]] = [dict()]
        cur: Dict[str, bool] = {}
        for t, st in enumerate(steps):
            a = st.action
            if a.action_type == ActionType.DIAGNOSE and a.service_id and t < len(ckpts):
                env.restore(ckpts[t])
                cur = dict(cur); cur[a.service_id] = svc_faulty(a.service_id)
            reveals_at.append(dict(cur))

        for f in er.forks:
            t = f.t_star
            if t >= len(ckpts) or t >= len(steps):
                continue
            reveals_before = reveals_at[t]  # what the agent knew before acting at t
            taken = steps[t].action
            alts = sample_alternate_actions(policy, steps[t].observation, taken, K=cfg.K, seed=0)
            action_set = [taken] + alts
            igs: List[float] = []
            env.restore(ckpts[t])  # one restore: DIAGNOSE has no side effect so faults are stable
            for a in action_set:
                if a.action_type == ActionType.DIAGNOSE and a.service_id in env._env.simulator.services:
                    igs.append(_ig_of_reveal(candidates, reveals_before, a.service_id, svc_faulty(a.service_id)))
                else:
                    igs.append(0.0)  # non-diagnose carries no root-cause IG (V_rem term, not IG)
            ig_taken = igs[0]; ig_mean = float(np.mean(igs))
            records.append({
                "ep": ep, "t_star": t,
                "action_type": taken.action_type.value,
                "advantage": float(f.cf_term),
                "delta_ig": float(ig_taken - ig_mean),
                "ig_taken": float(ig_taken), "ig_all": [float(x) for x in igs],
                "n_candidates": len(candidates), "n_revealed_before": len(reveals_before),
            })
        if (ep + 1) % 5 == 0 or args.smoke:
            print(f"[RQ2v2] ep {ep+1}/{args.num_episodes} records={len(records)} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    def pearson(x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        if len(x) < 3 or x.std() < 1e-9 or y.std() < 1e-9: return None
        return float(np.corrcoef(x, y)[0, 1])
    def spearman(x, y):
        if len(x) < 3: return None
        return pearson(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))

    A = [r["advantage"] for r in records]; G = [r["delta_ig"] for r in records]
    diag = [r for r in records if r["action_type"] == "DIAGNOSE"]
    Ad = [r["advantage"] for r in diag]; Gd = [r["delta_ig"] for r in diag]
    eta2 = None
    if len(records) >= 3:
        by_t = collections.defaultdict(list)
        for r in records: by_t[r["t_star"]].append(r["delta_ig"])
        grand = np.mean(G); ss = sum((g - grand) ** 2 for g in G)
        ssb = sum(len(v) * (np.mean(v) - grand) ** 2 for v in by_t.values())
        eta2 = float(ssb / ss) if ss > 1e-12 else None

    out = {
        "phase": "RQ2_v2_rootcause_IG", "adapter": args.adapter,
        "num_episodes": args.num_episodes, "num_records": len(records),
        "pearson_pooled": pearson(A, G), "spearman_pooled": spearman(A, G),
        "pearson_DIAGNOSE": pearson(Ad, Gd), "spearman_DIAGNOSE": spearman(Ad, Gd),
        "n_diagnose": len(diag), "eta2_deltaIG_on_tstar": eta2,
        "records_sample": records[:200], "status": "ACTUAL", "smoke": args.smoke,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.output, "w"), indent=2)
    print(f"[RQ2v2] DONE pooled ρ={out['pearson_pooled']} spear={out['spearman_pooled']} "
          f"DIAGNOSE ρ={out['pearson_DIAGNOSE']} (n={len(diag)}) η²={eta2} -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
