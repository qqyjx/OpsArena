#!/usr/bin/env python3
"""Evaluate a trained baseline (CAPO or P3 baseline) on held-out OpsArena scenarios.

Computes the 9 paper-Table-1 metrics:
  - Resolution Rate (RR) overall + by Easy/Medium/Hard difficulty
  - MTTR (mean-time-to-resolve, in simulator seconds)
  - CDS (collateral damage score)
  - DA (diagnosis accuracy)
  - RC-F1 (root-cause F1; macro over fault types)
  - Steps (avg steps to terminal state)

Output: real_capo/results/eval_<baseline>.json with full metric dict + status=ACTUAL.

Usage:
  python eval_baseline.py --baseline capo  --adapter real_capo/checkpoints/p2_full/adapter_latest
  python eval_baseline.py --baseline grpo  --adapter real_capo/checkpoints/p3_grpo/adapter_latest
  python eval_baseline.py --baseline react --adapter "" --num-scenarios 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

import contextlib  # noqa: E402
import os  # noqa: E402
import numpy as np  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True,
                    help="Name for output file: capo|grpo|rloo|agent_r1|istar|sft_syn|react")
    ap.add_argument("--adapter", default="",
                    help="Path to LoRA adapter directory; empty = base model (for react)")
    ap.add_argument("--model-path", default=os.environ.get("BASE_MODEL_PATH", "meta-llama/Llama-3.1-8B-Instruct"),
                    help="Base model: local directory or Hugging Face id (env BASE_MODEL_PATH sets the default)")
    ap.add_argument("--num-scenarios", type=int, default=100,
                    help="Held-out scenarios to evaluate (uses last 100 of full set)")
    ap.add_argument("--output", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0.0 = greedy decode for deterministic eval")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--t-max-steps", type=int, default=20)
    # v6 anti-reward-hacking eval flags. Off by default so eval numbers on
    # v4/v5 frozen ckpts (already published in results files) keep their
    # exact prior values. v6 ckpts should be eval'd with --strict-resolution.
    ap.add_argument("--strict-resolution", action="store_true",
                    help="Require ≥1 DIAGNOSE on true root-cause and ≥1 non-NOOP for resolved=True")
    ap.add_argument("--gate-time-bonus", action="store_true",
                    help="Zero out β·time bonus when diagnose-before-fix fails")
    ap.add_argument("--min-active-actions", type=int, default=0,
                    help="Minimum non-NOOP actions required for resolved=True (only with --strict-resolution)")
    ap.add_argument("--deterministic", action="store_true",
                    help="Force bit-reproducible eval: torch deterministic algorithms + cuDNN "
                         "deterministic + disable TF32. Needs CUBLAS_WORKSPACE_CONFIG=:4096:8 in env. "
                         "Mitigates the ~40%% run-to-run episode-flip from GPU FP nondeterminism.")
    ap.add_argument("--random-policy", action="store_true",
                    help="CPU smoke test: pick a random action at each step. No model, no GPU, no torch.")
    ap.add_argument("--legacy-clock-resolution", action="store_true",
                    help="Reproduce the criterion of the records submitted with the paper: an episode is "
                         "resolved when the services are healthy, even if the fault injector still holds "
                         "an active fault (for example after the clock limit). Default: the fault "
                         "injector must hold no active fault.")
    ap.add_argument("--stable-scenario-hash", action="store_true",
                    help="Deprecated no-op. The scenario generator always uses sha256(repr)[:8] now.")
    ap.add_argument("--log-episode-detail", action="store_true",
                    help="Add to each record: actions, end_time, injector_faults_at_end, done_reason, "
                         "scenario_fingerprint.")
    args = ap.parse_args()

    out_path = args.output or str(REPO / "real_capo" / "results" / f"eval_{args.baseline}.json")
    print(f"[eval] baseline={args.baseline} adapter={args.adapter or '(base)'} N={args.num_scenarios}", flush=True)

    from real_capo.core.simulator_wrapper import CheckpointableEnv
    from agents.base import AgentConfig
    from simulator.actions import ActionType
    from simulator.faults import FaultDifficulty

    torch = None
    if args.random_policy:
        # CPU smoke path: no model, no torch. The policy picks a random action each step.
        from real_capo.core.random_policy import RandomPolicy
        np.random.seed(args.seed)
        policy = RandomPolicy(seed=args.seed)
        print("[eval] random policy (no model loaded)", flush=True)
    else:
        import torch
        if args.deterministic:
            # Force bit-reproducible greedy decoding. GPU FP nondeterminism in the
            # forward pass flips occasional argmax tokens; over a 20-step rollout these
            # cascade into ~40% episode-level resolved flips run-to-run (measured). The
            # env var must be set BEFORE cuBLAS init (we set it in the launcher too).
            import os as _os
            _os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            print("[eval] DETERMINISTIC mode on (use_deterministic_algorithms + no-TF32)", flush=True)
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel

        from real_capo.core.llm_policy import LLMPolicy, make_hf_generate

        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            args.model_path, torch_dtype=torch.bfloat16,
            device_map="cuda:0", trust_remote_code=True,
        )

        if args.adapter and Path(args.adapter).exists():
            model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
            print(f"[eval] adapter loaded from {args.adapter}", flush=True)
        else:
            model = base
            print(f"[eval] no adapter — evaluating base model", flush=True)
        model.eval()

        generate = make_hf_generate(model, tok, device="cuda:0")
        policy = LLMPolicy(generate=generate, config=AgentConfig(model_name=args.model_path),
                          temperature=args.temperature, max_tokens=args.max_tokens)

    from simulator.core import SimulatorConfig as _SC
    if args.log_episode_detail:
        from real_capo.core import eval_instrumentation as _inst
    env = CheckpointableEnv(config=_SC(
        random_seed=0,
        strict_resolution=bool(args.strict_resolution),
        gate_time_bonus_on_diagnose=bool(args.gate_time_bonus),
        min_active_actions_for_resolved=int(args.min_active_actions),
        legacy_clock_resolution=bool(args.legacy_clock_resolution),
    ))
    print(
        f"[eval] strict_resolution={args.strict_resolution} "
        f"gate_time_bonus={args.gate_time_bonus} "
        f"min_active={args.min_active_actions} "
        f"legacy_clock_resolution={args.legacy_clock_resolution}",
        flush=True,
    )
    all_scenarios = list(env.scenarios)
    # Held-out: deterministic last N. Training iterates scenarios sequentially
    # (ep % 1080, <=500 episodes => scenarios 0-499 only), so the last-N
    # held-out sets (e.g. 780-1079) are disjoint from anything trained on.
    held_out = all_scenarios[-args.num_scenarios:]
    print(f"[eval] held-out {len(held_out)} scenarios out of {len(all_scenarios)}", flush=True)

    # Per-scenario records.
    records: List[Dict[str, Any]] = []
    t_start = time.time()
    for i, sc in enumerate(held_out):
        sid = getattr(sc, "scenario_id", str(i))
        diff = _difficulty(sc)
        # True root-cause from scenario for diagnosis-accuracy compute.
        true_rc = _true_root_cause(sc)
        # Rollout greedy.
        policy.reset()
        with (torch.no_grad() if torch is not None else contextlib.nullcontext()):
            obs, _ = env.reset(scenario_id=sid)
            resolved = False
            resolve_step = args.t_max_steps
            collateral = 0
            steps_taken = 0
            diag_correct = False
            diag_action_count = 0
            predicted_rc = None
            ep_done = False
            actions_log: List[Dict[str, Any]] = []
            for t in range(args.t_max_steps):
                action = policy.act(obs)
                if args.log_episode_detail:
                    actions_log.append(_inst.action_entry(t, action))
                if action.action_type == ActionType.DIAGNOSE:
                    diag_action_count += 1
                    # First diagnose attempt: check if it targeted the true root-cause service.
                    if predicted_rc is None:
                        predicted_rc = action.service_id or ""
                obs, _, done, info = env.step(action)
                steps_taken = t + 1
                if done:
                    ep_done = True
                    epr = info.get("episode_result")
                    if epr is not None:
                        resolved = bool(getattr(epr, "resolved", False))
                        resolve_step = int(getattr(epr, "total_steps", t + 1))
                        collateral = int(getattr(epr, "collateral_count", 0))
                    break

            # diagnosis correct if any diag action targeted the true-RC service.
            if predicted_rc and true_rc and predicted_rc == true_rc:
                diag_correct = True

        record = {
            "scenario_id": str(sid),
            "difficulty": diff,
            "true_root_cause": true_rc,
            "resolved": resolved,
            "resolve_step": resolve_step,
            "collateral_count": collateral,
            "steps": steps_taken,
            "diag_correct": diag_correct,
            "diag_action_count": diag_action_count,
            "predicted_root_cause": predicted_rc or "",
        }
        if args.log_episode_detail:
            record.update(_inst.episode_detail(env, sc, actions_log, ep_done))
        records.append(record)
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_start
            print(f"[eval] {i+1}/{len(held_out)} | RR={sum(r['resolved'] for r in records)/len(records):.3f} | "
                  f"elapsed={elapsed:.0f}s | est total={elapsed/(i+1)*len(held_out):.0f}s",
                  flush=True)

    metrics = _aggregate(records, args.t_max_steps)
    metrics["baseline"] = args.baseline
    metrics["adapter"] = args.adapter
    metrics["num_scenarios"] = len(held_out)
    metrics["status"] = "ACTUAL"
    metrics["records"] = records
    metrics["eval_flags"] = {"legacy_clock_resolution": bool(args.legacy_clock_resolution),
                             "log_episode_detail": bool(args.log_episode_detail)}
    metrics["evaluated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[eval] done. baseline={args.baseline}", flush=True)
    print(f"  RR={metrics['rr_all']:.3f} | RR_easy={metrics['rr_easy']:.3f} | "
          f"RR_med={metrics['rr_medium']:.3f} | RR_hard={metrics['rr_hard']:.3f}", flush=True)
    print(f"  MTTR={metrics['mttr']:.1f} | CDS={metrics['cds']:.3f} | "
          f"DA={metrics['da']:.3f} | RC-F1={metrics['rc_f1']:.3f} | Steps={metrics['steps']:.2f}", flush=True)
    print(f"  -> {out_path}", flush=True)
    return 0


def _difficulty(sc: Any) -> str:
    d = getattr(sc, "difficulty", None)
    if d is None:
        return "medium"
    if hasattr(d, "value"):
        d = d.value
    return str(d).lower()


def _true_root_cause(sc: Any) -> str:
    """First fault's first target service is the canonical 'true' root cause.

    OpsArena Fault dataclass exposes `target_services: List[str]` (not the
    older `service_id` we assumed). Falling back to legacy field names for
    safety, then empty string if nothing populates.
    """
    faults = getattr(sc, "faults", []) or []
    if not faults:
        return ""
    f = faults[0]
    targets = getattr(f, "target_services", None)
    if targets:
        return str(targets[0])
    return getattr(f, "service_id", getattr(f, "service", "") or "")


def _aggregate(records: List[Dict[str, Any]], t_max: int) -> Dict[str, Any]:
    n = max(1, len(records))
    by_diff: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_diff[r["difficulty"]].append(r)

    def rr_of(rs: List[Dict[str, Any]]) -> float:
        return float(sum(r["resolved"] for r in rs) / max(1, len(rs)))

    # Steps-based time → MTTR (paper reports seconds; simulator step = 1 second baseline).
    resolved_records = [r for r in records if r["resolved"]]
    mttr = float(np.mean([r["resolve_step"] for r in resolved_records])) if resolved_records else float(t_max)

    # CDS = avg collateral fraction.
    cds = float(np.mean([r["collateral_count"] for r in records])) / 15.0  # services average

    # DA = fraction of episodes where any diagnose action matched the true RC.
    da = float(np.mean([r["diag_correct"] for r in records]))

    # RC-F1: precision/recall over predicted_root_cause vs true_root_cause.
    tp = sum(1 for r in records if r["predicted_root_cause"] and r["predicted_root_cause"] == r["true_root_cause"])
    fp = sum(1 for r in records if r["predicted_root_cause"] and r["predicted_root_cause"] != r["true_root_cause"])
    fn = sum(1 for r in records if not r["predicted_root_cause"] and r["true_root_cause"])
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    rc_f1 = 2 * prec * rec / max(1e-9, prec + rec)

    return {
        "rr_all": rr_of(records),
        "rr_easy": rr_of(by_diff.get("easy", [])),
        "rr_medium": rr_of(by_diff.get("medium", [])),
        "rr_hard": rr_of(by_diff.get("hard", [])),
        "mttr": mttr,
        "cds": cds,
        "da": da,
        "rc_f1": rc_f1,
        "steps": float(np.mean([r["steps"] for r in records])),
        "n_easy": len(by_diff.get("easy", [])),
        "n_medium": len(by_diff.get("medium", [])),
        "n_hard": len(by_diff.get("hard", [])),
        "n_resolved": len(resolved_records),
    }


if __name__ == "__main__":
    sys.exit(main())
