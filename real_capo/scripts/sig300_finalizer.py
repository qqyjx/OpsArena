#!/usr/bin/env python3
"""300-scenario significance finalizer. Waits for the decisive 300-scenario evals,
redoes the per-scenario paired bootstrap on the larger held-out set (and on the
disjoint fresh-200 = scenarios[-300:-100], which NONE of the best-ckpt selection
touched), and writes SOTA_SIGNIFICANCE_300.json. Goal: see if CAPO>GRPO crosses p<0.05.
"""
import json, time
from pathlib import Path
import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
UE = RES / "unified_eval300"
CAPO = {"42": "capo_AB_s42", "123": "capo_AB_s123", "7": "capo_AB_s7"}
GRPO = {"42": "grpo_s42", "123": "grpo_s123", "7": "grpo_s7"}
NOCF = {"42": "nocf_s42", "123": "nocf_s123", "7": "nocf_s7"}
NEED = list(CAPO.values()) + list(GRPO.values())   # 决定性,必须等


def recs(lbl):
    d = json.load(open(UE / f"{lbl}.json"))
    return {r["scenario_id"]: int(bool(r["resolved"])) for r in d["records"]}


def per_scenario(group, sid_filter=None):
    seeds = [recs(l) for l in group.values()]
    sids = sorted(set(seeds[0]))
    if sid_filter is not None:
        sids = [s for s in sids if s in sid_filter]
    return np.array([np.mean([s.get(sid, 0) for s in seeds]) for sid in sids]), sids


def boot(a, b, rng, n=10000):
    d = a - b
    bs = np.array([(a[idx] - b[idx]).mean() for idx in (rng.integers(0, len(d), len(d)) for _ in range(n))])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"diff": float(d.mean()), "CI95": [float(lo), float(hi)],
            "P_a_greater": float(np.mean(bs > 0)), "significant_p05": bool(lo > 0)}


def main():
    t0 = time.time()
    while time.time() - t0 < 4 * 3600:
        if all((UE / f"{l}.json").exists() for l in NEED):
            break
        time.sleep(120)
    have = [l for l in NEED if (UE / f"{l}.json").exists()]
    print(f"[sig300] {len(have)}/{len(NEED)} decisive evals ready ({(time.time()-t0)/60:.0f}min)")
    if len(have) < len(NEED):
        print("[sig300] incomplete, aborting:", [l for l in NEED if l not in have]); return

    rng = np.random.default_rng(42)
    capo, sids = per_scenario(CAPO)
    grpo, _ = per_scenario(GRPO)
    out = {"_method": "per-scenario paired bootstrap on 300 held-out scenarios (mean over 3 seeds)",
           "n_scenarios_full": len(sids),
           "means_full": {"CAPO_AB": float(capo.mean()), "GRPO": float(grpo.mean())},
           "CAPO_vs_GRPO_full300": boot(capo, grpo, rng)}
    # disjoint fresh-200: scenarios that are in 300 but NOT in the original last-100
    last100 = set(sorted(sids)[-100:])
    fresh = set(sids) - last100
    if len(fresh) > 20:
        cf, _ = per_scenario(CAPO, fresh); gf, _ = per_scenario(GRPO, fresh)
        out["n_scenarios_fresh200"] = len(fresh)
        out["means_fresh200"] = {"CAPO_AB": float(cf.mean()), "GRPO": float(gf.mean())}
        out["CAPO_vs_GRPO_fresh200"] = boot(cf, gf, rng)
    if all((UE / f"{l}.json").exists() for l in NOCF.values()):
        nocf, _ = per_scenario(NOCF)
        out["means_full"]["noCF"] = float(nocf.mean())
        out["CAPO_vs_noCF_full300"] = boot(capo, nocf, rng)
    full = out["CAPO_vs_GRPO_full300"]
    out["verdict"] = (
        f"300场景: CAPO-A+B={capo.mean():.3f} vs GRPO={grpo.mean():.3f}, diff={full['diff']:+.3f} "
        f"CI{full['CI95']} P={full['P_a_greater']:.3f}. "
        + ("✅ 跨过 p<0.05 → 显著 SOTA!" if full["significant_p05"]
           else "⚠️ 仍不显著(CI含0),维持 competitive/可描述SOTA"))
    (RES / "SOTA_SIGNIFICANCE_300.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("[sig300]", out["verdict"])
    (RES / ".SIG300_DONE").touch()


if __name__ == "__main__":
    main()
