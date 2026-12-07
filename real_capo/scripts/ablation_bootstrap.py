#!/usr/bin/env python3
"""Reproduce the Appendix comparisons for fork placement and the KL term.

Use the final checkpoint at episode 500 for each arm and training seed.
Pair arms by scenario ID on the same 300 held-out scenarios. Report resolution
rate (RR), diagnostic accuracy (DA) and the rate of both outcomes (joint).
Use 10,000 paired resamples with replacement and Python's random seed 0.
Use the 251st and 9,750th sorted differences for the 95% interval. Exclude
zero from the interval to call a difference significant. Report the fraction
of resamples in which CAPO has a strictly higher rate.

Run the bootstrap for each seed in order (42, 123, 7). Pool the 900
(seed, scenario) pairs and resample those pairs for the pooled interval.
Keep the random draws assigned to these comparisons in the original analysis.
For the two evaluations of the same seed-42 CAPO checkpoint, count outcomes
in each evaluation and disagreements on paired IDs.
"""
import argparse
import json
import random
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = ("42", "123", "7")
OUTCOMES = ("rr", "da", "joint")
N_BOOT = 10_000
BOOT_SEED = 0
COMPARISONS = (
    ("capo_vs_randfork", "random_fork", "entropy-guided fork placement vs random placement"),
    ("capo_vs_klsoff", "kl_off", "KL regularisation on vs off"),
)


def records(path):
    data = json.loads(path.read_text())
    rows = data["records"]
    by_id = {row["scenario_id"]: row for row in rows}
    expected = {f"scenario_{i:04d}" for i in range(780, 1080)}
    if data.get("status") != "ACTUAL" or len(rows) != 300 or by_id.keys() != expected:
        raise ValueError(f"{path.name}: expected the 300 held-out IDs in an ACTUAL evaluation")
    return [by_id[i] for i in sorted(by_id)]


def outcomes(rows):
    rr = [float(bool(row["resolved"])) for row in rows]
    da = [float(bool(row["diag_correct"])) for row in rows]
    return {"rr": rr, "da": da, "joint": [r * d for r, d in zip(rr, da)]}


def bootstrap(a, b, rng):
    n = len(a)
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    diffs = []
    for _ in range(N_BOOT):
        indices = [rng.randrange(n) for _ in range(n)]
        diff = sum(a[i] for i in indices) / n - sum(b[i] for i in indices) / n
        diffs.append(diff)
    diffs.sort()
    lo = diffs[int(0.025 * N_BOOT)]
    hi = diffs[int(0.975 * N_BOOT) - 1]
    return {
        "a_pct": round(100 * mean_a, 2),
        "b_pct": round(100 * mean_b, 2),
        "diff_pp": round(100 * (mean_a - mean_b), 2),
        "ci95_pp": [round(100 * lo, 2), round(100 * hi, 2)],
        "p_a_greater": round(sum(d > 0 for d in diffs) / N_BOOT, 4),
        "significant_p05": lo > 0 or hi < 0,
    }


def skip_indices(rng, size, count):
    """Advance through count randrange(size) draws, including rejected samples."""
    bits = size.bit_length()
    while count:
        if rng.getrandbits(bits) < size:
            count -= 1


def comparison(capo, control, description, rng):
    per_seed = {}
    for seed in SEEDS:
        per_seed[seed] = {
            o: bootstrap(capo[seed][o], control[seed][o], rng) for o in OUTCOMES
        }
    pooled = {}
    for o in OUTCOMES:
        a = [x for s in SEEDS for x in capo[s][o]]
        b = [x for s in SEEDS for x in control[s][o]]
        result = bootstrap(a, b, rng)
        sig = [s for s in SEEDS if per_seed[s][o]["significant_p05"]]
        diffs = [per_seed[s][o]["diff_pp"] for s in SEEDS]
        result.update(
            seeds_significant=sig,
            n_seeds_significant=len(sig),
            sign_consistent_across_seeds=min(diffs) >= 0 or max(diffs) <= 0,
        )
        pooled[o] = result
    return {"_desc": description, "per_seed": per_seed, "pooled": pooled}


def reeval_noise(first, second):
    cell = {}
    disagreement = {}
    for o in OUTCOMES:
        a, b = first[o], second[o]
        ra = 100 * sum(a) / len(a)
        rb = 100 * sum(b) / len(b)
        cell[o] = {"a_pct": round(ra, 2), "b_pct": round(rb, 2), "abs_gap_pp": round(abs(ra - rb), 2)}
        disagreement[o] = round(100 * sum(x != y for x, y in zip(a, b)) / len(a), 2)
    cell["per_scenario_disagreement_pct"] = disagreement
    return cell


def analyze(results_dir):
    matched = results_dir / "matched_controls"
    ablations = results_dir / "ablations_300"
    capo = {s: outcomes(records(matched / f"capo_final_s{s}.json")) for s in SEEDS}
    rng = random.Random(BOOT_SEED)
    # Three preceding comparisons used the same generator. Each drew three
    # outcomes per seed and three outcomes from the pooled pairs.
    n = len(capo["42"]["rr"])
    draws = N_BOOT * len(OUTCOMES) * len(SEEDS) * n
    for _ in range(3):
        skip_indices(rng, n, draws)
        skip_indices(rng, n * len(SEEDS), draws)
    comparisons = {}
    for key, prefix, desc in COMPARISONS:
        control = {s: outcomes(records(ablations / f"{prefix}_s{s}.json")) for s in SEEDS}
        comparisons[key] = comparison(capo, control, desc, rng)
    second = outcomes(records(ablations / "capo_final_s42_second_eval.json"))
    return {
        "comparisons": comparisons,
        "reeval_noise": {"capo/s42/adapter_ep500": reeval_noise(capo["42"], second)},
    }


def markdown(result):
    lines = ["# Fork placement and KL term", ""]
    for key, _, desc in COMPARISONS:
        cell = result["comparisons"][key]
        lines.extend([f"## {desc[0].upper() + desc[1:]}", "",
                      "| Seed | Outcome | CAPO (%) | Control (%) | Difference (pp) | 95% interval (pp) |",
                      "|---|---|---:|---:|---:|---:|"])
        for seed, values in [*cell["per_seed"].items(), ("Pooled", cell["pooled"])]:
            for o in OUTCOMES:
                r = values[o]
                lo, hi = r["ci95_pp"]
                lines.append(f"| {seed} | {o.upper()} | {r['a_pct']:.1f} | {r['b_pct']:.1f} | "
                             f"{r['diff_pp']:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
        lines.append("")
    lines.extend(["## Second evaluation of the seed-42 CAPO checkpoint", "",
                  "| Outcome | First (%) | Second (%) | Absolute gap (pp) | IDs that changed (%) |",
                  "|---|---:|---:|---:|---:|"])
    noise = result["reeval_noise"]["capo/s42/adapter_ep500"]
    for o in OUTCOMES:
        r = noise[o]
        lines.append(f"| {o.upper()} | {r['a_pct']:.1f} | {r['b_pct']:.1f} | {r['abs_gap_pp']:.1f} | "
                     f"{noise['per_scenario_disagreement_pct'][o]:.1f} |")
    return "\n".join(lines) + "\n"


def selftest():
    first = random.Random(BOOT_SEED)
    second = random.Random(BOOT_SEED)
    for n in (3, 8, 12):
        skip_indices(first, n, 125)
        for _ in range(125):
            second.randrange(n)
        assert first.getstate() == second.getstate()
    a, b = [1, 0, 1], [1, 0, 1]
    result = bootstrap(a, b, first)
    assert result["ci95_pp"] == [0, 0] and result["p_a_greater"] == 0
    result = bootstrap([0, 0, 0], [1, 1, 1], first)
    assert result["diff_pp"] == -100 and result["ci95_pp"] == [-100, -100]
    assert result["significant_p05"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "opsarena-readouts")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        print("ablation_bootstrap selftest passed")
        return
    result = analyze(args.results_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ABLATION_VERDICTS.json").write_text(json.dumps(result, indent=2) + "\n")
    report = markdown(result)
    (args.out_dir / "ABLATION_VERDICTS.md").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
