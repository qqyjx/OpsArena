#!/usr/bin/env python3
"""统一重测 finalizer：等 unified_eval/*.json 全到 → 同一 harness 下的真实主表 + SOTA 判决。

解决两个历史问题：
 (1) provenance — 旧 GRPO 24%(pinned)/14%(v6) 是同一 ckpt 不同 sim；现在全部当前 HEAD sim 同 harness。
 (2) GRPO late-collapse — 两个 GRPO seed 都 late-decay，公平起见取每 seed 的 best ckpt(early-stopping)。

输出：results/GRPO_FINAL_VERDICT.json + results/MAIN_TABLE_unified.json + touch .GRPO_FINALIZER_DONE
"""
import json, time, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UE = ROOT / "real_capo/results/unified_eval"
RES = ROOT / "real_capo/results"

# seed group → 候选 label（GRPO 取 best；CAPO/noCF 每 seed 一个）
GRPO = {"42": ["grpo_s42_ep200", "grpo_s42_ep300", "grpo_s42_latest"],
        "123": ["grpo_s123_ep100", "grpo_s123_ep150", "grpo_s123_ep200"],
        "7": ["grpo_s7_ep150", "grpo_s7_ep200", "grpo_s7_ep250"]}
# CAPO-A+B = igshape(broadcast_coef+ig_shaping+include_fix_fork), best-ckpt per seed like GRPO
CAPO = {"42": ["capo_AB_s42_ep500", "capo_AB_s42_ep300"],
        "123": ["capo_AB_s123_ep500", "capo_AB_s123_ep300"],
        "7": ["capo_AB_s7_ep500", "capo_AB_s7_ep300"]}
CAPO_OLD = {"42": "capo_old_s42", "123": "capo_old_s123"}   # 旧 CAPO(无 A+B), p2_full_v6
NOCF = {"42": "nocf_s42", "123": "nocf_s123", "7": "nocf_s7"}
WEAK = ["rloo", "agent_r1", "istar", "sft_syn", "react"]   # 主表用,不进 verdict
VERDICT_LABELS = ([l for v in GRPO.values() for l in v] + [l for v in CAPO.values() for l in v]
                  + list(CAPO_OLD.values()) + list(NOCF.values()))
ALL = VERDICT_LABELS + WEAK


def rr(label):
    p = UE / f"{label}.json"
    if not p.exists():
        return None
    try:
        return float(json.load(open(p)).get("rr_all"))
    except Exception:
        return None


def metrics(label):
    p = UE / f"{label}.json"
    if not p.exists():
        return {}
    try:
        d = json.load(open(p))
        return {k: d.get(k) for k in ["rr_all", "rr_easy", "rr_medium", "rr_hard", "mttr", "rc_f1", "steps"]}
    except Exception:
        return {}


def main():
    t0 = time.time()
    # 等全部到齐(或 4h 超时后用已有的)
    while time.time() - t0 < 4 * 3600:
        have = [l for l in ALL if (UE / f"{l}.json").exists()]
        if len(have) == len(ALL):
            break
        time.sleep(120)
    have = [l for l in ALL if (UE / f"{l}.json").exists()]
    print(f"[finalizer] {len(have)}/{len(ALL)} 结果到齐 (用时 {(time.time()-t0)/60:.0f}min)")

    # GRPO best-ckpt per seed
    grpo_best = {}
    for sd, cands in GRPO.items():
        vals = [(l, rr(l)) for l in cands if rr(l) is not None]
        if vals:
            blbl, bval = max(vals, key=lambda x: x[1])
            grpo_best[sd] = {"best_label": blbl, "rr": bval, "all": dict(vals)}
    grpo_vals = [v["rr"] for v in grpo_best.values()]
    # CAPO-A+B best-ckpt per seed (same early-stopping treatment as GRPO)
    capo_best = {}
    for sd, cands in CAPO.items():
        vals = [(l, rr(l)) for l in cands if rr(l) is not None]
        if vals:
            blbl, bval = max(vals, key=lambda x: x[1])
            capo_best[sd] = {"best_label": blbl, "rr": bval, "all": dict(vals)}
    capo_vals = {sd: v["rr"] for sd, v in capo_best.items()}
    capo_old_vals = {sd: rr(l) for sd, l in CAPO_OLD.items() if rr(l) is not None}
    nocf_vals = {sd: rr(l) for sd, l in NOCF.items() if rr(l) is not None}

    def mstd(xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return None, None, 0
        return (round(st.mean(xs), 4),
                round(st.pstdev(xs), 4) if len(xs) > 1 else 0.0, len(xs))

    capo_m, capo_s, capo_n = mstd(list(capo_vals.values()))
    capoold_m, capoold_s, capoold_n = mstd(list(capo_old_vals.values()))
    grpo_m, grpo_s, grpo_n = mstd(grpo_vals)
    nocf_m, nocf_s, nocf_n = mstd(list(nocf_vals.values()))

    # SOTA 判决
    ranked = sorted([("CAPO-A+B", capo_m), ("GRPO(best)", grpo_m), ("noCF", nocf_m)],
                    key=lambda x: (x[1] is not None, x[1] or -1), reverse=True)
    top = ranked[0]
    capo_is_sota = capo_m is not None and all(
        (capo_m >= (v or -1)) for k, v in [("GRPO(best)", grpo_m), ("noCF", nocf_m)])
    # 诚实评估 margin 是否超过噪声(2pp 在 std 内 = 不显著)
    margin = (capo_m - grpo_m) if (capo_m is not None and grpo_m is not None) else None
    pooled_sd = (((capo_s or 0) ** 2 + (grpo_s or 0) ** 2) ** 0.5) if margin is not None else None
    margin_clear = bool(margin is not None and pooled_sd is not None and margin > pooled_sd)
    verdict = {
        "_generated_after": "unified re-eval, single harness + current HEAD sim, GRPO best-ckpt(early-stop)",
        "harness": "num-scenarios=100 strict-resolution gate-time-bonus min-active=1 seed=42 temp=0 max-tok=80 t-max=20",
        "CAPO_AB": {"mean": capo_m, "std": capo_s, "n_seeds": capo_n, "per_seed_best": capo_best,
                    "note": "igshape(broadcast+ig_shaping+fix_fork), best-ckpt per seed"},
        "CAPO_old": {"mean": capoold_m, "std": capoold_s, "n_seeds": capoold_n, "per_seed": capo_old_vals,
                     "note": "无 A+B 的旧 CAPO (p2_full_v6) — 参考行"},
        "GRPO_best_ckpt": {"mean": grpo_m, "std": grpo_s, "n_seeds": grpo_n,
                           "per_seed_best": grpo_best,
                           "note": "early-stopping per seed; 两 seed late-collapse 故取 best ckpt(对 baseline 最有利=最保守)"},
        "noCF": {"mean": nocf_m, "std": nocf_s, "n_seeds": nocf_n, "per_seed": nocf_vals},
        "ranking": ranked,
        "CAPO_is_SOTA": bool(capo_is_sota),
        "CAPO_vs_GRPO_margin": margin,
        "margin_exceeds_pooled_std": margin_clear,
        "pooled_std": pooled_sd,
        "top_method": top[0],
        "verdict_text": (
            f"CAPO-A+B={capo_m}±{capo_s} vs GRPO(best)={grpo_m}±{grpo_s} vs noCF={nocf_m}. "
            + ("CAPO-A+B 领先" if capo_is_sota else f"{top[0]} 领先")
            + (f"，margin={margin:.3f} " + ("> pooled_std 显著 ✅" if margin_clear
               else f"≤ pooled_std({pooled_sd:.3f}) 在噪声内,只能说 competitive/可描述SOTA ⚠️")
               if margin is not None else "")),
        "missing": [l for l in ALL if l not in have],
    }
    (RES / "GRPO_FINAL_VERDICT.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False))

    # 主表(全方法全列,同 harness) — glob 收全 unified_eval/ 下任何已出的结果
    present = sorted(p.stem for p in UE.glob("*.json"))
    table = {l: metrics(l) for l in present}
    table["_summary"] = {"CAPO_AB": verdict["CAPO_AB"], "GRPO_best": verdict["GRPO_best_ckpt"],
                         "noCF": verdict["noCF"], "CAPO_is_SOTA": verdict["CAPO_is_SOTA"]}
    (RES / "MAIN_TABLE_unified.json").write_text(json.dumps(table, indent=2, ensure_ascii=False))

    print("[finalizer]", verdict["verdict_text"])
    (RES / ".GRPO_FINALIZER_DONE").touch()
    print("[finalizer] DONE → GRPO_FINAL_VERDICT.json + MAIN_TABLE_unified.json + .GRPO_FINALIZER_DONE")


if __name__ == "__main__":
    main()
