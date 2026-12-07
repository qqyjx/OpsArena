#!/usr/bin/env python3
"""Reproduce the Table 4 whole-trajectory control.

Compare the final checkpoints at episode 500 on scenario ids 0780 through 1079.
Use all three CAPO seeds (42, 123 and 7). A control seed passes the training
gate if its evaluation exists, its adapter moved and at least one non-empty
update has positive mean KL. Exclude failed seeds. Require two passing control
seeds for a comparison. Report the always-DIAGNOSE and never-DIAGNOSE shares
for this control. These shares do not affect its registered training gate.

Subtract the control from CAPO for resolution rate (RR) and diagnosis accuracy
(DA). Draw training seeds with replacement, then draw scenarios with replacement
within each drawn seed. Draw independently for each arm. For the secondary
analysis, pool all records within each arm and draw records independently.
Use 10,000 resamples and one NumPy default_rng(42). Run the two-stage bootstrap
for RR then DA, followed by the pooled bootstrap for RR then DA. Report the
2.5th and 97.5th percentiles. Read an interval above zero as higher and one
below zero as lower. Read any other interval as indistinguishable.
"""
import argparse
import json
from pathlib import Path
from tempfile import gettempdir

import numpy as np


REPO = Path(__file__).resolve().parents[2]
SEEDS = ("42", "123", "7")
METRICS = {"RR": "resolved", "DA": "diag_correct"}
SCENARIO_IDS = [f"scenario_{number:04d}" for number in range(780, 1080)]
RESAMPLES = 10_000
RNG_SEED = 42


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def policy(records):
    return {
        "RR": sum(bool(row["resolved"]) for row in records) / len(records),
        "DA": sum(bool(row["diag_correct"]) for row in records) / len(records),
        "mean_steps": float(np.mean([row["steps"] for row in records])),
        "share_diagnose_every_step": float(np.mean([
            row["diag_action_count"] == row["steps"] for row in records
        ])),
        "share_no_diagnose": float(np.mean([row["diag_action_count"] == 0 for row in records])),
    }


def load_records(path):
    records = sorted(load(path)["records"], key=lambda row: row["scenario_id"])
    if [row["scenario_id"] for row in records] != SCENARIO_IDS:
        raise ValueError(f"Expected one record per held-out scenario in {path.name}")
    return records


def training_gate(directory, fork_positions):
    evaluation = directory / "eval_ep500_300.json"
    curves = directory / "curves.json"
    adapter = directory / "adapter_check.json"
    if not fork_positions:
        for path in (evaluation, curves, adapter):
            if not path.is_file():
                raise FileNotFoundError(path)

    gate = {"eval": evaluation.is_file()}
    if curves.is_file():
        rows = load(curves)["curves"]
        # A skipped batch can produce two rows for the same episode.
        updates = [row for row in rows if row.get("batch_size_effective", 0) > 0]
        steps = sum(row["batch_size_effective"] for row in updates)
        gate.update(
            n_curve_rows=len(rows),
            n_batches=len({row["episode"] for row in rows}),
            n_updates=len(updates),
            n_updates_kl_pos=sum(row.get("kl_mean", 0) > 0 for row in updates),
            last_update_episode=max((row["episode"] for row in updates), default=None),
            optimizer_steps=steps,
            mean_samples_per_update=round(steps / len(updates), 1) if updates else None,
        )
        if fork_positions:
            stds = [row["batch_adv_std"] for row in rows if "batch_adv_std" in row]
            gate["mean_batch_adv_std"] = round(float(np.mean(stds)), 4) if stds else None
    if adapter.is_file():
        check = load(adapter)
        gate["adapter"] = {key: check[key] for key in ("n_lora_B", "max_abs_lora_B", "moved")}
    gate["valid"] = bool(
        gate["eval"] and gate.get("n_updates_kl_pos", 0) and gate.get("adapter", {}).get("moved")
    )
    return gate


def two_stage(arm, rng, count):
    seeds, scenarios = arm.shape
    seed_draws = rng.integers(0, seeds, (count, seeds))
    scenario_draws = rng.integers(0, scenarios, (count, seeds, scenarios))
    return arm[seed_draws[:, :, None], scenario_draws].mean(axis=2).mean(axis=1)


def pooled(arm, rng, count):
    records = arm.ravel()
    draws = rng.integers(0, records.size, (count, records.size))
    return records[draws].mean(axis=1)


def bootstrap(capo, control, draw, rng, n=RESAMPLES):
    differences = np.empty(n)
    for start in range(0, n, 500):
        count = min(500, n - start)
        differences[start:start + count] = draw(capo, rng, count) - draw(control, rng, count)
    lo, hi = np.percentile(differences, [2.5, 97.5])
    return {
        "diff": float(capo.mean() - control.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_gt0": float(np.mean(differences > 0)),
        "reading": "higher" if lo > 0 else "lower" if hi < 0 else "indistinguishable",
    }


def compare(capo, control):
    def matrix(arm, field):
        return np.array([[bool(row[field]) for row in records] for records in arm])

    matrices = {metric: (matrix(capo, field), matrix(control, field))
                for metric, field in METRICS.items()}
    rng = np.random.default_rng(RNG_SEED)
    results = {}
    for name, draw in (("two_stage", two_stage), ("pooled", pooled)):
        for metric, (left, right) in matrices.items():
            results[f"{name}_{metric}"] = bootstrap(left, right, draw, rng)
    results["seed_means"] = {
        metric: {"CAPO": left.mean(axis=1).tolist(), "woCF": right.mean(axis=1).tolist()}
        for metric, (left, right) in matrices.items()
    }
    return results


def readout(data_dir, arm, collapse_gate):
    fork_positions = collapse_gate is not None
    capo = {s: load_records(data_dir / f"capo_final_s{s}.json") for s in SEEDS}
    base = policy(load_records(data_dir / "untrained_base.json"))
    controls = {}
    policies = {}
    gates = {}
    for seed in SEEDS:
        directory = data_dir / f"{arm}_s{seed}"
        gate = training_gate(directory, fork_positions)
        if gate["eval"]:
            controls[seed] = load_records(directory / "eval_ep500_300.json")
            policies[seed] = policy(controls[seed])
        if fork_positions:
            collapse_gate(gate, policies.get(seed))
        gates[seed] = gate
    valid = [seed for seed in SEEDS if gates[seed]["valid"]]
    out = {
        "rng": f"numpy default_rng({RNG_SEED})",
        "resamples": RESAMPLES,
        "gate_training": gates,
        "valid_seeds": valid,
        "base_policy_descriptive": base,
        "policy_check_descriptive": {
            "CAPO": {s: policy(records) for s, records in capo.items()},
            "woCF": policies,
        },
    }
    if fork_positions:
        out["gate2_max_share"] = 0.90
        out["degenerate"] = len(valid) < 2
    if len(valid) >= 2:
        out["results"] = compare(capo.values(), [controls[s] for s in valid])
    else:
        out["readout"] = "Fewer than two control seeds passed the registered gates."
    return out


def interval(result):
    return (f"{100 * result['diff']:+.1f} [{100 * result['ci_lo']:+.1f}, "
            f"{100 * result['ci_hi']:+.1f}] ({result['reading']})")


def markdown(title, out):
    lines = [f"# {title}", "", f"Valid control seeds are {', '.join(out['valid_seeds']) or 'none'}.", ""]
    if "results" in out:
        lines += ["CAPO minus control in percentage points, with 95% bootstrap intervals.", "",
                  "| Bootstrap | RR | DA |", "|---|---|---|"]
        for key, label in (("two_stage", "Two-stage"), ("pooled", "Pooled")):
            rr, da = [interval(out["results"][f"{key}_{metric}"]) for metric in METRICS]
            lines.append(f"| {label} | {rr} | {da} |")
    else:
        lines.append(out["readout"])
    lines += ["", "| Control seed | Non-empty updates | All batches | Positive KL updates | Adapter moved "
              "| Optimizer steps | Samples per non-empty update | Passed training gate | Passed collapse gate |",
              "|---|---:|---:|---:|---|---:|---:|---|---|"]
    for seed, gate in out["gate_training"].items():
        lines.append(
            f"| {seed} | {gate.get('n_updates', 'n/a')} | {gate.get('n_batches', 'n/a')} "
            f"| {gate.get('n_updates_kl_pos', 'n/a')} | {gate.get('adapter', {}).get('moved', 'n/a')} "
            f"| {gate.get('optimizer_steps', 'n/a')} | {gate.get('mean_samples_per_update', 'n/a')} "
            f"| {gate.get('gate1', gate['valid'])} | {gate.get('gate2', 'n/a')} |"
        )
    lines += ["", "| Policy | RR (%) | DA (%) | Mean steps | Always DIAGNOSE | Never DIAGNOSE |",
              "|---|---:|---:|---:|---:|---:|"]
    rows = [(f"{arm} s{seed}", values) for arm, seeds in out["policy_check_descriptive"].items()
            for seed, values in seeds.items()]
    rows.append(("Untrained base", out["base_policy_descriptive"]))
    for label, values in rows:
        lines.append(f"| {label} | {100 * values['RR']:.1f} | {100 * values['DA']:.1f} "
                     f"| {values['mean_steps']:.2f} | {values['share_diagnose_every_step']:.2f} "
                     f"| {values['share_no_diagnose']:.2f} |")
    return "\n".join(lines) + "\n"


def selftest():
    # Constant but unequal arms have a known interval for any resample.
    left = np.ones((3, 4))
    right = np.zeros((2, 4))
    rng = np.random.default_rng(RNG_SEED)
    for draw in (two_stage, pooled):
        assert bootstrap(left, right, draw, rng, n=20) == {
            "diff": 1.0, "ci_lo": 1.0, "ci_hi": 1.0, "p_gt0": 1.0, "reading": "higher",
        }


def run(script, arm, title, description, collapse_gate=None, test=selftest):
    parser = argparse.ArgumentParser(description=description.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=REPO / "results" / "matched_controls",
                        help="directory with CAPO and control records")
    parser.add_argument("--out-dir", type=Path, default=Path(gettempdir()) / "opsarena-readouts",
                        help="directory for the JSON and Markdown read-outs")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        test()
        print(f"{script} selftest passed")
        return
    out = readout(args.data_dir, arm, collapse_gate)
    report = markdown(title, out)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{script}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / f"{script.upper()}.md").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    run("nocf_traj_readout", "whole_trajectory", "Whole-trajectory control", __doc__)
