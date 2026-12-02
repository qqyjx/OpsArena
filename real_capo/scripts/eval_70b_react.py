"""Evaluate Llama-3.3-70B-Instruct ReAct base (no LoRA) on OpsArena held-out
100 scenarios. Uses device_map='auto' for 4-GPU tensor parallel sharding.

Output: real_capo/results/reeval_parserfix/eval_react_70b_parserfix.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "simulation" / "experiments"))

from transformers import AutoTokenizer, AutoModelForCausalLM

from real_capo.core.llm_policy import LLMPolicy, GenerateCall
from real_capo.core.simulator_wrapper import CheckpointableEnv
from agents.base import AgentConfig
from simulator.actions import ActionType
from simulator.faults import FaultDifficulty
from simulator.core import SimulatorConfig as _SC


def _difficulty(sc) -> str:
    d = getattr(sc, "difficulty", None)
    return getattr(d, "value", str(d)).lower()


def _true_root_cause(sc) -> str:
    for f in getattr(sc, "faults", []):
        ts = getattr(f, "target_services", None)
        if ts:
            return ts[0]
    return ""


def make_multi_gpu_generate(model, tokenizer) -> GenerateCall:
    """device_map='auto' version of make_hf_generate.
    Inputs go to the device of the first parameter."""
    def _gen(prompt: str, *, max_tokens: int, temperature: float, seed: int) -> Dict[str, Any]:
        torch.manual_seed(seed)
        device = next(model.parameters()).device
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                return_dict_in_generate=True,
                output_scores=True,
            )
        gen_ids = out.sequences[0, inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        token_logprobs: List[float] = []
        completion_lp = 0.0
        for t, score in zip(gen_ids.tolist(), out.scores):
            logp = torch.log_softmax(score[0], dim=-1)[t].item()
            token_logprobs.append(logp)
            completion_lp += logp
        return {"text": text, "logprob": completion_lp, "token_logprobs": token_logprobs}
    return GenerateCall(fn=_gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="meta-llama/Llama-3.3-70B-Instruct")
    ap.add_argument("--num-scenarios", type=int, default=100)
    ap.add_argument("--output", default="real_capo/results/reeval_parserfix/eval_react_70b_parserfix.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--t-max-steps", type=int, default=20)
    args = ap.parse_args()

    print(f"[eval-70b] starting, model={args.model_path}, N={args.num_scenarios}", flush=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("[eval-70b] loading tokenizer + 70B model with device_map=auto ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    n_devices = len({p.device for p in model.parameters()})
    print(f"[eval-70b] model loaded across {n_devices} devices", flush=True)

    generate = make_multi_gpu_generate(model, tok)
    policy = LLMPolicy(
        generate=generate,
        config=AgentConfig(model_name=args.model_path),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    env = CheckpointableEnv(config=_SC(
        random_seed=0,
        strict_resolution=True,
        gate_time_bonus_on_diagnose=True,
        min_active_actions_for_resolved=1,
    ))
    all_scenarios = list(env.scenarios)
    held_out = all_scenarios[-args.num_scenarios:]
    print(f"[eval-70b] held-out {len(held_out)} scenarios out of {len(all_scenarios)}", flush=True)

    records: List[Dict[str, Any]] = []
    t_start = time.time()
    for i, sc in enumerate(held_out):
        sid = getattr(sc, "scenario_id", str(i))
        diff = _difficulty(sc)
        true_rc = _true_root_cause(sc)

        policy.reset()
        with torch.no_grad():
            obs, _ = env.reset(scenario_id=sid)
            resolved = False
            resolve_step = args.t_max_steps
            collateral_count = 0
            steps = 0
            diag_action_count = 0
            diag_hit = False
            predicted_rc = ""
            for step in range(args.t_max_steps):
                action = policy.act(obs)
                if action.action_type == ActionType.DIAGNOSE:
                    diag_action_count += 1
                    if action.service_id == true_rc:
                        diag_hit = True
                        predicted_rc = action.service_id
                obs, reward, done, info = env.step(action)
                steps = step + 1
                if done:
                    er = info.get("episode_result")
                    resolved = bool(getattr(er, "resolved", False))
                    collateral_count = int(getattr(er, "collateral_count", 0))
                    if resolved:
                        resolve_step = steps
                    break
            if not predicted_rc and diag_hit:
                predicted_rc = true_rc

        records.append({
            "scenario_id": str(sid),
            "difficulty": diff,
            "true_root_cause": true_rc,
            "resolved": resolved,
            "resolve_step": resolve_step,
            "collateral_count": collateral_count,
            "steps": steps,
            "diag_correct": diag_hit,
            "diag_action_count": diag_action_count,
            "predicted_root_cause": predicted_rc,
        })

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_start
            rr = sum(r["resolved"] for r in records) / len(records)
            est = elapsed / (i + 1) * len(held_out)
            print(f"[eval-70b] {i+1}/{len(held_out)} | RR={rr:.3f} | elapsed={int(elapsed)}s | est total={int(est)}s", flush=True)

    # aggregate
    n = len(records)
    by_diff = {d: [r for r in records if r["difficulty"] == d] for d in ("easy", "medium", "hard")}
    rr_all = sum(r["resolved"] for r in records) / n
    metrics = {
        "rr_all": rr_all,
        "rr_easy": (sum(r["resolved"] for r in by_diff["easy"]) / len(by_diff["easy"])) if by_diff["easy"] else 0.0,
        "rr_medium": (sum(r["resolved"] for r in by_diff["medium"]) / len(by_diff["medium"])) if by_diff["medium"] else 0.0,
        "rr_hard": (sum(r["resolved"] for r in by_diff["hard"]) / len(by_diff["hard"])) if by_diff["hard"] else 0.0,
        "mttr": sum(r["resolve_step"] for r in records) / n,
        "cds": sum(r["collateral_count"] for r in records) / n,
        "da": sum(1 for r in records if r["diag_correct"]) / n,
        "rc_f1": sum(1 for r in records if r["diag_correct"]) / n,  # simplified
        "steps": sum(r["steps"] for r in records) / n,
        "n_easy": len(by_diff["easy"]),
        "n_medium": len(by_diff["medium"]),
        "n_hard": len(by_diff["hard"]),
        "n_resolved": sum(r["resolved"] for r in records),
        "baseline": "react",
        "adapter": "",
        "num_scenarios": n,
        "status": "ACTUAL",
        "model_path": args.model_path,
        "records": records,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, default=str))
    print(f"[eval-70b] done. RR={rr_all:.3f} | easy={metrics['rr_easy']:.3f} | med={metrics['rr_medium']:.3f} | hard={metrics['rr_hard']:.3f} | DA={metrics['da']:.3f}", flush=True)
    print(f"[eval-70b] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
