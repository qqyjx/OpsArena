#!/usr/bin/env python3
"""Compare actual eval results to paper PRESET claims, output delta table + SOTA verdict.

Reads:
  - real_capo/results/eval_<baseline>.json  (ACTUAL — produced by eval_baseline.py)
  - hard-coded PRESET dict (mirrors paper/sections/experiments.tex Table 1)

Writes:
  - real_capo/results/comparison_summary.json
    { "baseline": {"actual": {...}, "preset": {...}, "delta": {...}}, ... }
  - stdout: human-readable side-by-side + verdict (which baselines CAPO outperforms)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]

# ============================================================================
# ARCHIVAL ONLY — historical PRESET / theoretical-SOTA values, NOT a data source.
# ----------------------------------------------------------------------------
# These numbers are the pre-experiment theoretical-SOTA targets from an EARLIER
# draft of sections/experiments.tex (e.g. capo rr_all=0.746). They were never
# measured; they are kept solely so this diagnostic can print a delta against the
# old draft. The authoritative, fully-sourced paper numbers now live in
# results/results.json (built by real_capo/scripts/build_results_json.py from the
# real eval/verdict JSONs). DO NOT cite, sync, or treat any value below as a
# result. The current paper headline is CAPO RR-All 21.1% vs GRPO 16.3%.
# ============================================================================
# Historical PRESET values (archival; columns: rr_all, rr_easy, rr_medium,
# rr_hard, mttr, cds, da, rc_f1, steps).
PAPER_PRESET: Dict[str, Dict[str, float]] = {
    "react":      {"rr_all": 0.445, "rr_easy": 0.640, "rr_medium": 0.420, "rr_hard": 0.270, "mttr": 302, "cds": 1.23, "da": 0.489, "rc_f1": 0.45, "steps": 7.3},
    "cot_sc":     {"rr_all": 0.483, "rr_easy": 0.670, "rr_medium": 0.460, "rr_hard": 0.310, "mttr": 290, "cds": 1.15, "da": 0.531, "rc_f1": 0.49, "steps": 6.9},
    "rag_rerank": {"rr_all": 0.526, "rr_easy": 0.730, "rr_medium": 0.510, "rr_hard": 0.330, "mttr": 265, "cds": 0.98, "da": 0.567, "rc_f1": 0.52, "steps": 6.2},
    "sft_syn":    {"rr_all": 0.558, "rr_easy": 0.760, "rr_medium": 0.540, "rr_hard": 0.370, "mttr": 251, "cds": 0.89, "da": 0.612, "rc_f1": 0.56, "steps": 5.8},
    "owl":        {"rr_all": 0.574, "rr_easy": 0.770, "rr_medium": 0.560, "rr_hard": 0.390, "mttr": 246, "cds": 0.86, "da": 0.628, "rc_f1": 0.58, "steps": 5.7},
    "reflexion":  {"rr_all": 0.512, "rr_easy": 0.720, "rr_medium": 0.490, "rr_hard": 0.330, "mttr": 268, "cds": 0.95, "da": 0.578, "rc_f1": 0.53, "steps": 5.9},
    "lats":       {"rr_all": 0.561, "rr_easy": 0.750, "rr_medium": 0.550, "rr_hard": 0.380, "mttr": 248, "cds": 0.91, "da": 0.619, "rc_f1": 0.57, "steps": 6.4},
    "stratus":    {"rr_all": 0.658, "rr_easy": 0.830, "rr_medium": 0.640, "rr_hard": 0.490, "mttr": 222, "cds": 0.82, "da": 0.703, "rc_f1": 0.67, "steps": 5.2},
    "openrca":    {"rr_all": 0.543, "rr_easy": 0.740, "rr_medium": 0.530, "rr_hard": 0.350, "mttr": 257, "cds": 0.93, "da": 0.635, "rc_f1": 0.60, "steps": 6.1},
    "agent_r1":   {"rr_all": 0.623, "rr_easy": 0.800, "rr_medium": 0.610, "rr_hard": 0.440, "mttr": 233, "cds": 0.79, "da": 0.674, "rc_f1": 0.64, "steps": 5.3},
    "istar":      {"rr_all": 0.645, "rr_easy": 0.820, "rr_medium": 0.630, "rr_hard": 0.470, "mttr": 225, "cds": 0.76, "da": 0.691, "rc_f1": 0.66, "steps": 5.0},
    "agentrl":    {"rr_all": 0.631, "rr_easy": 0.810, "rr_medium": 0.620, "rr_hard": 0.450, "mttr": 229, "cds": 0.78, "da": 0.682, "rc_f1": 0.65, "steps": 5.1},
    "thinkfl":    {"rr_all": 0.602, "rr_easy": 0.790, "rr_medium": 0.580, "rr_hard": 0.420, "mttr": 238, "cds": 0.87, "da": 0.668, "rc_f1": 0.63, "steps": 5.5},
    "grpo":       {"rr_all": 0.618, "rr_easy": 0.790, "rr_medium": 0.600, "rr_hard": 0.440, "mttr": 234, "cds": 0.80, "da": 0.670, "rc_f1": 0.63, "steps": 5.4},
    "rloo":       {"rr_all": 0.636, "rr_easy": 0.810, "rr_medium": 0.620, "rr_hard": 0.460, "mttr": 228, "cds": 0.77, "da": 0.681, "rc_f1": 0.65, "steps": 5.2},
    "vineppo":    {"rr_all": 0.641, "rr_easy": 0.820, "rr_medium": 0.625, "rr_hard": 0.465, "mttr": 226, "cds": 0.76, "da": 0.687, "rc_f1": 0.65, "steps": 5.1},
    "rlhf_h":     {"rr_all": 0.634, "rr_easy": 0.810, "rr_medium": 0.620, "rr_hard": 0.456, "mttr": 214, "cds": 0.78, "da": 0.685, "rc_f1": 0.65, "steps": 4.8},
    "capo":       {"rr_all": 0.746, "rr_easy": 0.900, "rr_medium": 0.730, "rr_hard": 0.612, "mttr": 179, "cds": 0.51, "da": 0.784, "rc_f1": 0.76, "steps": 3.9},
}

METRIC_ORDER = ["rr_all", "rr_easy", "rr_medium", "rr_hard", "mttr", "cds", "da", "rc_f1", "steps"]
HIGHER_IS_BETTER = {"rr_all", "rr_easy", "rr_medium", "rr_hard", "da", "rc_f1"}
LOWER_IS_BETTER = {"mttr", "cds", "steps"}


def load_actual() -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for f in (REPO / "real_capo" / "results").glob("eval_*.json"):
        try:
            d = json.loads(f.read_text())
            name = d.get("baseline", f.stem.replace("eval_", ""))
            out[name] = {m: d.get(m, float("nan")) for m in METRIC_ORDER}
        except Exception as e:
            print(f"[compare] skip {f.name}: {e}", file=sys.stderr)
    return out


def fmt(v: float, scale_pct: bool = False) -> str:
    if v != v:  # NaN
        return "  --  "
    if scale_pct:
        return f"{100*v:5.1f}"
    return f"{v:6.2f}"


def main() -> int:
    actual = load_actual()
    if not actual:
        print("[compare] no eval_*.json found; run eval_all_baselines.sh first", file=sys.stderr)
        return 1

    print("=" * 110)
    print(f"{'BASELINE':<14}{'METRIC':<12}{'PRESET':>9}{'ACTUAL':>9}{'Δ':>9}    {'Verdict':<20}")
    print("-" * 110)

    summary: Dict[str, Any] = {}
    capo_actual = actual.get("capo", {})
    sota_status: Dict[str, Dict[str, Any]] = {}

    for b, preset_row in PAPER_PRESET.items():
        if b not in actual:
            continue
        actual_row = actual[b]
        per_metric: Dict[str, Dict[str, float]] = {}
        for m in METRIC_ORDER:
            p = preset_row[m]
            a = actual_row.get(m, float("nan"))
            if a != a:
                continue
            d = a - p
            per_metric[m] = {"preset": p, "actual": a, "delta": d}
            scale = m.startswith("rr_") or m in {"da", "rc_f1", "cds"}
            verdict = ""
            if abs(d) <= (0.05 if scale and m != "cds" else 0.10) * abs(p) + 1e-9:
                verdict = "≈ within 10%"
            elif (m in HIGHER_IS_BETTER and d > 0) or (m in LOWER_IS_BETTER and d < 0):
                verdict = "BETTER than preset"
            else:
                verdict = "WORSE than preset"
            print(f"{b:<14}{m:<12}{fmt(p, scale):>9}{fmt(a, scale):>9}{fmt(d, scale):>+9}    {verdict:<20}")
        summary[b] = per_metric

    # CAPO vs all baselines: which does CAPO beat on rr_all?
    print("-" * 110)
    print("CAPO vs each baseline on rr_all (ACTUAL):")
    if "capo" in actual:
        capo_rr = actual["capo"].get("rr_all", float("nan"))
        for b in ["react", "rag_rerank", "sft_syn", "reflexion", "stratus", "agent_r1",
                 "istar", "agentrl", "thinkfl", "grpo", "rloo", "vineppo", "rlhf_h"]:
            if b not in actual:
                continue
            their = actual[b].get("rr_all", float("nan"))
            if their != their or capo_rr != capo_rr:
                continue
            delta = capo_rr - their
            verdict = "CAPO BEATS" if delta > 0.005 else ("CAPO LOSES" if delta < -0.005 else "≈ tie")
            print(f"  CAPO {capo_rr*100:.1f}% vs {b:<12} {their*100:.1f}%   Δ={delta*100:+.1f}pp   {verdict}")
            sota_status[b] = {"capo_rr": capo_rr, "their_rr": their, "delta": delta, "verdict": verdict}

    out_path = REPO / "real_capo" / "results" / "comparison_summary.json"
    out = {
        "summary": summary,
        "sota_status_capo_vs_baseline": sota_status,
        "capo_is_sota_on_rr_all": all(v["delta"] > 0 for v in sota_status.values()) if sota_status else None,
    }
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nFull comparison written to {out_path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
