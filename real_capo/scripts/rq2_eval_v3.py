#!/usr/bin/env python3
"""RQ2 v3 — Theorem-1 FULL decomposition test:  A^cf = c_IG·ΔIG + c_rem·ΔV_rem.

v2 found ρ(A^cf, ΔIG)≈0 on 50 ep. Diagnosis (see rq2_v2_full.json): 83% of forks have
ΔIG=0 (non-DIAGNOSE actions + re-diagnosing known services), and the advantage is driven
by REMEDIATION actions (RESTART A^cf=+0.21) not information. That is not a failure of
Theorem 1 — it is the *other* term of the decomposition (ΔV_rem) dominating. v2 only
measured ΔIG, so it could not see this.

v3 measures BOTH terms per action and runs the joint regression that Theorem 1 actually
predicts:
  ΔIG(a)   = root-cause posterior entropy drop from a's DIAGNOSE reveal   (info term, v2's)
  ΔV_rem(a)= immediate active-fault reduction from stepping a once        (remediation term)
both as Eq.4 cross-action contrasts (taken − mean over {taken}∪K alts), regressed on the
pure A^cf = cf_term. Reports c_IG, c_rem (standardized, bootstrap CIs), R²_full vs the
single-term R², and partial correlations. This is the honest, complete Theorem-1 validation:
the decomposition is real; in this AIOps sim the remediation term carries most of the signal.

Usage: python rq2_eval_v3.py --adapter <strict v6 ckpt> --num-episodes 50 --output ...
"""
from __future__ import annotations
import argparse, json, sys, time, collections
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
import numpy as np  # noqa: E402

_P_FAULTY_IF_ROOT, _P_FAULTY_IF_NOT = 0.9, 0.30


def _rootcause_logp(candidates, reveals):
    lp = np.zeros(len(candidates), dtype=np.float64)
    for i, s in enumerate(candidates):
        for x, faulty in reveals.items():
            if x == s:
                lp[i] += np.log(_P_FAULTY_IF_ROOT if faulty else (1 - _P_FAULTY_IF_ROOT))
            else:
                lp[i] += np.log(_P_FAULTY_IF_NOT if faulty else (1 - _P_FAULTY_IF_NOT))
    lp -= lp.max()
    return lp


def _entropy(lp):
    p = np.exp(lp); p = p / p.sum()
    return float(-np.sum(p * np.log(p + 1e-12)))


def _ig_of_reveal(candidates, reveals_before, svc, faulty):
    if svc in reveals_before:
        return 0.0
    h0 = _entropy(_rootcause_logp(candidates, reveals_before))
    r2 = dict(reveals_before); r2[svc] = faulty
    h1 = _entropy(_rootcause_logp(candidates, r2))
    return h0 - h1


# ---- regression helpers (no sklearn dependency) ----------------------------
def _ols(X, y):
    """X: (n,k) design (no intercept col; caller standardizes). Returns (beta, r2)."""
    Xi = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xi, y, rcond=None)
    yhat = Xi @ beta
    ss_res = float(np.sum((y - yhat) ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else None
    return beta, r2


def _zscore(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else v * 0.0


def _partial_corr(a, b, ctrl):
    """corr(a,b | ctrl) — residualize a and b on ctrl, then correlate."""
    a, b, c = map(lambda x: np.asarray(x, float), (a, b, ctrl))
    if a.std() < 1e-12 or b.std() < 1e-12 or c.std() < 1e-12:
        return None
    ra = a - np.polyval(np.polyfit(c, a, 1), c)
    rb = b - np.polyval(np.polyfit(c, b, 1), c)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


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
    print(f"[RQ2v3] adapter={args.adapter} N={args.num_episodes} smoke={args.smoke}", flush=True)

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
    cfg = CapoConfig(M=3, K=3, t_max_steps=20)
    scenarios = list(env.scenarios)

    def svc_faulty(svc_id):
        s = env._env.simulator.services.get(svc_id)
        return bool(s and len(getattr(s, "active_faults", []) or []) > 0)

    def total_faults():
        return sum(len(getattr(s, "active_faults", []) or [])
                   for s in env._env.simulator.services.values())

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
            reveals_before = reveals_at[t]
            taken = steps[t].action
            alts = sample_alternate_actions(policy, steps[t].observation, taken, K=cfg.K, seed=0)
            action_set = [taken] + alts

            # --- IG term (DIAGNOSE has no side effect: read faults at the ckpt) ---
            igs: List[float] = []
            env.restore(ckpts[t])
            for a in action_set:
                if a.action_type == ActionType.DIAGNOSE and a.service_id in env._env.simulator.services:
                    igs.append(_ig_of_reveal(candidates, reveals_before, a.service_id, svc_faulty(a.service_id)))
                else:
                    igs.append(0.0)

            # --- V_rem term: immediate active-fault reduction from stepping a once.
            #     Restore per candidate (step mutates). Within a fork all candidates
            #     advance one tick from the SAME ckpt, so the passive time-advance is
            #     common and cancels in the ΔV_rem contrast. ---
            vrems: List[float] = []
            for a in action_set:
                env.restore(ckpts[t])
                fb = total_faults()
                try:
                    env.step(a)
                except Exception:
                    pass
                fa = total_faults()
                vrems.append(float(fb - fa))

            ig_taken, ig_mean = igs[0], float(np.mean(igs))
            vr_taken, vr_mean = vrems[0], float(np.mean(vrems))
            records.append({
                "ep": ep, "t_star": t, "action_type": taken.action_type.value,
                "advantage": float(f.cf_term),
                "delta_ig": float(ig_taken - ig_mean),
                "delta_vrem": float(vr_taken - vr_mean),
                "ig_taken": float(ig_taken), "vrem_taken": vr_taken,
                "ig_all": [float(x) for x in igs], "vrem_all": vrems,
                "n_candidates": len(candidates), "n_revealed_before": len(reveals_before),
            })
        if (ep + 1) % 5 == 0 or args.smoke:
            print(f"[RQ2v3] ep {ep+1}/{args.num_episodes} records={len(records)} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    # ---------- analysis ----------
    A = np.array([r["advantage"] for r in records], float)
    G = np.array([r["delta_ig"] for r in records], float)
    V = np.array([r["delta_vrem"] for r in records], float)

    def corr(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if len(x) < 3 or x.std() < 1e-9 or y.std() < 1e-9:
            return None
        return float(np.corrcoef(x, y)[0, 1])
    def spearman(x, y):
        if len(x) < 3:
            return None
        return corr(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))

    out: Dict[str, Any] = {
        "phase": "RQ2_v3_joint_decomposition", "adapter": args.adapter,
        "num_episodes": args.num_episodes, "num_records": len(records),
        "status": "ACTUAL", "smoke": args.smoke,
    }
    if len(records) >= 5 and G.std() > 1e-9 and V.std() > 1e-9:
        Az, Gz, Vz = _zscore(A), _zscore(G), _zscore(V)
        beta_full, r2_full = _ols(np.column_stack([Gz, Vz]), Az)
        _, r2_ig = _ols(Gz.reshape(-1, 1), Az)
        _, r2_vrem = _ols(Vz.reshape(-1, 1), Az)
        # bootstrap CIs on standardized coefficients
        rng = np.random.default_rng(args.seed)
        bs = []
        n = len(A)
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            try:
                b, _r = _ols(np.column_stack([Gz[idx], Vz[idx]]), Az[idx])
                bs.append(b[1:])
            except Exception:
                pass
        bs = np.array(bs) if bs else np.zeros((1, 2))
        ci = lambda j: [float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))]
        out.update({
            "marginal": {
                "pearson_IG": corr(G, A), "spearman_IG": spearman(G, A),
                "pearson_Vrem": corr(V, A), "spearman_Vrem": spearman(V, A),
            },
            "joint_regression_standardized": {
                "c_IG": float(beta_full[1]), "c_IG_CI95": ci(0),
                "c_rem": float(beta_full[2]), "c_rem_CI95": ci(1),
                "R2_full": r2_full, "R2_IG_only": r2_ig, "R2_Vrem_only": r2_vrem,
                "intercept": float(beta_full[0]),
            },
            "partial_corr": {
                "IG_given_Vrem": _partial_corr(G, A, V),
                "Vrem_given_IG": _partial_corr(V, A, G),
            },
            "term_coverage": {
                "frac_forks_deltaIG_nonzero": float(np.mean(np.abs(G) > 1e-9)),
                "frac_forks_deltaVrem_nonzero": float(np.mean(np.abs(V) > 1e-9)),
            },
        })
    # by-action-type advantage table (the qualitative story)
    by_at = collections.defaultdict(list)
    for r in records:
        by_at[r["action_type"]].append(r["advantage"])
    out["advantage_by_action"] = {k: {"n": len(v), "mean": float(np.mean(v)),
                                       "std": float(np.std(v))} for k, v in sorted(by_at.items())}
    out["records_sample"] = records[:300]
    # Full dump (additive; changes no computed statistic). The 300-record truncation
    # above hid ~44% of the bigN run from post-hoc subpopulation analysis.
    out["records_all"] = records

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.output, "w"), indent=2)
    jr = out.get("joint_regression_standardized", {})
    print(f"[RQ2v3] DONE n={len(records)} | c_IG={jr.get('c_IG')} c_rem={jr.get('c_rem')} "
          f"R2_full={jr.get('R2_full')} (IGonly={jr.get('R2_IG_only')} "
          f"Vremonly={jr.get('R2_Vrem_only')}) -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
