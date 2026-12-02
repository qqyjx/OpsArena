#!/usr/bin/env python3
"""noCF 公平 best-ckpt finalizer — 扛 session 关。
等 9 个 nocf_s{42,123,7}_ep{100,150,200}.json 全出 → 每 seed 取 best-ckpt →
对 CAPO-A+B（best-ckpt）做 per-scenario 配对 bootstrap → 诚实判定「CF 是否真胜自身消融」。
输出 NOCF_FAIR_VERDICT.json。
"""
import json, time, glob, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UE = ROOT / "real_capo/results/unified_eval300"
SEEDS = ["s42", "s123", "s7"]
EPS = ["ep100", "ep150", "ep200"]
CAPO = {"s42": "capo_AB_s42", "s123": "capo_AB_s123", "s7": "capo_AB_s7"}  # 已存的 CAPO best-ckpt


def rr(label):
    p = UE / f"{label}.json"
    if not p.exists():
        return None
    try:
        return float(json.load(open(p)).get("rr_all"))
    except Exception:
        return None


def resolved_by_scenario(label):
    d = json.load(open(UE / f"{label}.json"))
    return {r["scenario_id"]: int(bool(r["resolved"])) for r in d["records"]}


def main():
    t0 = time.time()
    need = [f"nocf_{sd}_{ep}" for sd in SEEDS for ep in EPS]
    while time.time() - t0 < 5 * 3600:
        if all((UE / f"{l}.json").exists() for l in need):
            break
        time.sleep(120)
    have = [l for l in need if (UE / f"{l}.json").exists()]
    if len(have) < len(need):
        print(f"[nocf-fair] incomplete {len(have)}/{len(need)}, abort"); return

    # noCF best-ckpt per seed
    nocf_best = {}
    for sd in SEEDS:
        cands = {ep: rr(f"nocf_{sd}_{ep}") for ep in EPS}
        best_ep = max(cands, key=lambda e: cands[e] if cands[e] is not None else -1)
        nocf_best[sd] = {"best_ep": best_ep, "rr": cands[best_ep], "all": cands}
    nocf_mean = float(np.mean([v["rr"] for v in nocf_best.values()]))
    capo_vals = {sd: rr(CAPO[sd]) for sd in SEEDS}
    capo_mean = float(np.mean([v for v in capo_vals.values() if v is not None]))

    # per-scenario 配对 bootstrap CAPO vs noCF(best-ckpt)
    rng = np.random.default_rng(42)
    capo_seeds = [resolved_by_scenario(CAPO[sd]) for sd in SEEDS]
    nocf_seeds = [resolved_by_scenario(f"nocf_{sd}_{nocf_best[sd]['best_ep']}") for sd in SEEDS]
    sids = sorted(set(capo_seeds[0]) & set(nocf_seeds[0]))
    cv = np.array([np.mean([s.get(i, 0) for s in capo_seeds]) for i in sids])
    nv = np.array([np.mean([s.get(i, 0) for s in nocf_seeds]) for i in sids])
    diff = cv - nv
    bs = np.array([(cv[idx] - nv[idx]).mean()
                   for idx in (rng.integers(0, len(diff), len(diff)) for _ in range(10000))])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p_capo_gt = float(np.mean(bs > 0))
    sig = bool(lo > 0)

    out = {
        "_method": "noCF best-ckpt per seed (fair, same as CAPO/GRPO); per-scenario paired bootstrap on 300",
        "CAPO_AB_mean": round(capo_mean, 4), "CAPO_per_seed": capo_vals,
        "noCF_best_mean": round(nocf_mean, 4), "noCF_best_per_seed": nocf_best,
        "CAPO_vs_noCF": {"diff": float(diff.mean()), "CI95": [float(lo), float(hi)],
                         "P_capo_greater": p_capo_gt, "significant_p05": sig},
        "n_scenarios": len(sids),
        "verdict": (
            f"CAPO-A+B={capo_mean:.3f} vs noCF(best-ckpt)={nocf_mean:.3f}, diff={diff.mean():+.3f} "
            f"CI[{lo:.3f},{hi:.3f}] P={p_capo_gt:.3f}. "
            + ("✅ CF 机制显著胜过自身消融 (p<0.05) — novelty 成立"
               if sig else
               "⚠️ CF 机制【未】显著胜过自身消融 (CI 含 0) — novelty 核心受挑战，需 reframe/补方法。这是诚实结论，必须如实写。")),
    }
    (ROOT / "real_capo/results/NOCF_FAIR_VERDICT.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("[nocf-fair]", out["verdict"])

    (ROOT / "real_capo/results/.NOCF_FAIR_DONE").touch()
    print("[nocf-fair] DONE")


if __name__ == "__main__":
    main()
