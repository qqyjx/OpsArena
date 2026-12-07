#!/usr/bin/env python3
"""Read the six instance-paired checkpoint evaluations for Table 2.

Print the Markdown read-out. Use --out-dir to also save the JSON and Markdown.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PAIRED_DIR = ROOT / "results" / "paired_seeds_partA"
UNPAIRED_FILE = ROOT / "real_capo" / "results" / "SOTA_SIGNIFICANCE_300.json"
B_RESAMPLES = 10_000
RNG_SEED = 42
N_IDS = 300
IDS = [f"scenario_{i:04d}" for i in range(780, 1080)]

# The insertion order is the registered evaluation order.
PART_A = {
    "capo_s42": ("p2_v6_igshape", "adapter_ep300"), "grpo_s42": ("p3_grpo_v6", "adapter_ep200"),
    "capo_s123": ("p2_v6_igshape_seed123", "adapter_ep300"), "grpo_s123": ("p3_grpo_v6_seed123", "adapter_ep150"),
    "capo_s7": ("p2_v6_igshape_seed7", "adapter_ep500"), "grpo_s7": ("p3_grpo_v6_seed7", "adapter_ep250"),
}
class Ev:
    """One evaluation file reduced to arrays over the 300 ids (sorted)."""

    def __init__(self, label, d):
        self.label, self.d = label, d
        R = d["records"]
        self.recs = {r["scenario_id"]: r for r in R}
        self.ids = sorted(self.recs)
        self.n = len(R)

    def vec(self, ids, fn):
        return np.array([int(bool(fn(self.recs[i]))) for i in ids], dtype=np.int64)


def check_shape(ev):
    """Structural problems of one evaluation; an empty list means usable."""
    p = []
    if ev.n != N_IDS or ev.ids != IDS:
        p.append("ids are not scenario_0780..scenario_1079 (300)")
    fl = ev.d.get("eval_flags") or {}
    if not (fl.get("stable_scenario_hash") and fl.get("log_episode_detail")):
        p.append("eval_flags missing: not run with --stable-scenario-hash --log-episode-detail")
    need = ("scenario_fingerprint", "actions", "end_time", "injector_faults_at_end", "done_reason")
    if any(k not in r for r in ev.recs.values() for k in need):
        p.append("records lack the episode-detail fields")
    return p


def instance_gate(evs):
    """PREREG gate on the instances: per id the fingerprint must be identical in all evaluations.
    Reference = the most frequent fingerprint per id (ties: the lexicographically smaller). An evaluation with any id off the
    reference fails. Returns {label: [list of mismatching ids]} (empty list = pass) and the reference."""
    ref = {}
    for i in IDS:
        cnt = {}
        for e in evs.values():
            r = e.recs.get(i)
            if r is not None and "scenario_fingerprint" in r:
                cnt[r["scenario_fingerprint"]] = cnt.get(r["scenario_fingerprint"], 0) + 1
        if cnt:
            ref[i] = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    bad = {}
    for lab, e in evs.items():
        bad[lab] = [i for i in IDS if i in ref and e.recs.get(i, {}).get("scenario_fingerprint") != ref[i]]
    return bad, ref


def policy(e):
    R = list(e.recs.values())
    n = len(R)
    return {"RR": sum(bool(r["resolved"]) for r in R) / n,
            "DA": sum(bool(r["diag_correct"]) for r in R) / n,
            "mean_steps": float(np.mean([r["steps"] for r in R])),
            "share_diagnose_every_step": float(np.mean([r.get("diag_action_count") == r["steps"] for r in R])),
            "share_no_diagnose": float(np.mean([r.get("diag_action_count") == 0 for r in R]))}


def criterion(e):
    """Descriptive criterion check: resolved episodes that end with a fault left in the injector."""
    R = list(e.recs.values())
    res = [r for r in R if r["resolved"]]
    left = [r for r in res if r["injector_faults_at_end"]]
    by_reason = {}
    for r in res:
        by_reason[r["done_reason"]] = by_reason.get(r["done_reason"], 0) + 1
    return {"n": len(R), "n_resolved": len(res), "n_resolved_fault_left": len(left),
            "RR": len(res) / len(R), "RR_empty_injector": (len(res) - len(left)) / len(R),
            "resolved_by_done_reason": by_reason,
            "n_episodes_with_CONFIG_action": sum(any(a["type"] == "CONFIG" for a in r["actions"]) for r in R)}


def _summ(obs, diffs):
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(obs), "ci_lo": float(lo), "ci_hi": float(hi), "p_gt0": float(np.mean(diffs > 0))}


def word(r):
    return "higher" if r["ci_lo"] > 0 else "lower" if r["ci_hi"] < 0 else "indistinguishable"


def two_stage_paired(Ma, Mb, rng, n=B_RESAMPLES, chunk=500):
    """Resample the seeds of each arm with replacement, then resample the ids with replacement; one id draw per resample,
    shared by both arms and all their seeds. Ma, Mb: (seeds, ids) 0/1 matrices."""
    Sa, N = Ma.shape
    Sb = Mb.shape[0]
    Ma, Mb = Ma.astype(float), Mb.astype(float)
    out = np.empty(n)
    for s in range(0, n, chunk):
        c = min(chunk, n - s)
        sa = rng.integers(0, Sa, (c, Sa))
        sb = rng.integers(0, Sb, (c, Sb))
        ids = rng.integers(0, N, (c, N))
        va = Ma[sa[:, :, None], ids[:, None, :]].mean(axis=2).mean(axis=1)
        vb = Mb[sb[:, :, None], ids[:, None, :]].mean(axis=2).mean(axis=1)
        out[s:s + c] = va - vb
    return _summ(Ma.mean() - Mb.mean(), out)


def id_bootstrap(Ma, Mb, rng, n=B_RESAMPLES, chunk=500):
    """Secondary: bootstrap over ids of the seed-averaged per-id difference."""
    d = Ma.astype(float).mean(axis=0) - Mb.astype(float).mean(axis=0)
    N = len(d)
    out = np.empty(n)
    for s in range(0, n, chunk):
        c = min(chunk, n - s)
        out[s:s + c] = d[rng.integers(0, N, (c, N))].mean(axis=1)
    return _summ(d.mean(), out)


def seed_permutation_p(a_vals, b_vals):
    """Exact one-sided permutation p (CAPO higher): all splits of the pooled seed values into len(a) vs len(b)."""
    v = list(a_vals) + list(b_vals)
    k, n = len(a_vals), len(v)
    obs = np.mean(a_vals) - np.mean(b_vals)
    cnt = tot = 0
    for comb in itertools.combinations(range(n), k):
        rest = [i for i in range(n) if i not in comb]
        stat = np.mean([v[i] for i in comb]) - np.mean([v[i] for i in rest])
        tot += 1
        cnt += stat >= obs - 1e-12
    return {"p": cnt / tot, "n_splits": tot, "observed_diff": float(obs)}


def pair_table(Ma, Mb, a_names, b_names):
    rows, higher = [], 0
    for i, an in enumerate(a_names):
        for j, bn in enumerate(b_names):
            ra, rb = Ma[i].mean(), Mb[j].mean()
            higher += ra > rb
            rows.append({"capo": an, "grpo": bn, "RR_capo": float(ra), "RR_grpo": float(rb),
                         "only_capo": int(((Ma[i] == 1) & (Mb[j] == 0)).sum()),
                         "only_grpo": int(((Ma[i] == 0) & (Mb[j] == 1)).sum())})
    return {"rows": rows, "n_pairs": len(rows), "n_pairs_capo_higher": int(higher)}


def analysis(capo, grpo, rng):
    """capo, grpo: lists of (name, Ev). Returns the PREREG statistics for one comparison."""
    ids = IDS
    em = [i for i in ids if capo[0][1].recs[i]["difficulty"] in ("easy", "medium")]
    mats = {}
    for m, fn in (("RR", lambda r: r["resolved"]), ("DA", lambda r: r["diag_correct"])):
        mats[m] = (np.array([e.vec(ids, fn) for _, e in capo]), np.array([e.vec(ids, fn) for _, e in grpo]))
    mats["RR_easy_medium"] = (np.array([e.vec(em, lambda r: r["resolved"]) for _, e in capo]),
                              np.array([e.vec(em, lambda r: r["resolved"]) for _, e in grpo]))
    res = {"n_ids": len(ids), "n_ids_easy_medium": len(em)}
    for m in ("RR", "DA", "RR_easy_medium"):
        r = two_stage_paired(*mats[m], rng)
        r["reading"] = word(r)
        res[f"two_stage_{m}"] = r
    r = id_bootstrap(*mats["RR"], rng)
    r["reading"] = word(r)
    res["id_bootstrap_RR"] = r
    ca = [float(x) for x in mats["RR"][0].mean(axis=1)]
    gb = [float(x) for x in mats["RR"][1].mean(axis=1)]
    res["seed_RR"] = {"CAPO": dict(zip([n for n, _ in capo], ca)), "GRPO": dict(zip([n for n, _ in grpo], gb))}
    res["seed_DA"] = {"CAPO": [float(x) for x in mats["DA"][0].mean(axis=1)], "GRPO": [float(x) for x in mats["DA"][1].mean(axis=1)]}
    res["permutation"] = seed_permutation_p(ca, gb)
    res["pairs"] = pair_table(mats["RR"][0], mats["RR"][1], [n for n, _ in capo], [n for n, _ in grpo])
    return res


def paired_readout(evaluations):
    problems = {}
    for label, evaluation in evaluations.items():
        issues = check_shape(evaluation)
        if Path(evaluation.d.get("adapter") or "").name != "_".join(PART_A[label]):
            issues.append("unexpected adapter checkpoint")
        problems[evaluation.label] = issues

    usable = {e.label: e for e in evaluations.values() if not problems[e.label]}
    bad_ids, reference = instance_gate(usable)
    gates = {}
    for label in PART_A:
        key = f"A:{label}"
        if label not in evaluations:
            gates[key] = {"pass": False, "reason": "missing evaluation"}
        elif problems[key]:
            gates[key] = {"pass": False, "reason": "; ".join(problems[key])}
        else:
            bad = bad_ids[key]
            gates[key] = {"pass": not bad, "n_ids_off_reference": len(bad), "ids_off_reference": bad[:10]}

    passed = {label: ev for label, ev in usable.items() if gates[label]["pass"]}
    arms = {"CAPO": [], "GRPO": []}
    for label in PART_A:
        key = f"A:{label}"
        if key in passed:
            method, seed = label.split("_")
            arms[method.upper()].append((seed, passed[key]))

    capo, grpo = arms["CAPO"], arms["GRPO"]
    if len(capo) >= 2 and len(grpo) >= 2:
        result = analysis(capo, grpo, np.random.default_rng(RNG_SEED))
        result["arms"] = {method: [seed for seed, _ in arm] for method, arm in arms.items()}
    else:
        result = {"not_computed": f"fewer than 2 evaluations in an arm (CAPO {len(capo)}, GRPO {len(grpo)})"}
    return {
        "rng": f"numpy default_rng({RNG_SEED})",
        "resamples": B_RESAMPLES,
        "rng_order": ["two_stage_RR", "two_stage_DA", "two_stage_RR_easy_medium", "id_bootstrap_RR"],
        "gate_instances": gates,
        "instance_reference_sha256": hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest(),
        "policy_all": {k: policy(passed[k]) for k in sorted(passed)},
        "criterion_check": {k: criterion(passed[k]) for k in sorted(passed)},
        "A": result,
    }


def readout(runs_dir):
    evaluations, hashes = {}, {}
    for label in PART_A:
        path = runs_dir / label / "eval_300.json"
        if path.is_file():
            raw = path.read_bytes()
            hashes[f"results/paired_seeds_partA/{label}/eval_300.json"] = hashlib.sha256(raw).hexdigest()
            evaluations[label] = Ev(f"A:{label}", json.loads(raw))
    report = paired_readout(evaluations)
    # The original checkpoints used different instances for the same scenario id.
    raw = UNPAIRED_FILE.read_bytes()
    original = json.loads(raw)
    source = UNPAIRED_FILE.relative_to(ROOT).as_posix()
    hashes[source] = hashlib.sha256(raw).hexdigest()
    report["unpaired"] = {
        "source": source,
        "n_ids": original["n_scenarios_full"],
        "RR_capo": original["means_full"]["CAPO_AB"],
        "RR_grpo": original["means_full"]["GRPO"],
        "diff": original["CAPO_vs_GRPO_full300"]["diff"],
        "scenario_CI95": original["CAPO_vs_GRPO_full300"]["CI95"],
    }
    report["input_sha256"] = hashes
    return report


def interval(result):
    return (f"{100 * result['diff']:+.1f} pp "
            f"[{100 * result['ci_lo']:+.1f}, {100 * result['ci_hi']:+.1f}]")


def render(report):
    original = report["unpaired"]
    lo, hi = original["scenario_CI95"]
    lines = [
        "# Table 2. Instance-paired re-evaluation", "",
        f"The original unpaired evaluations had resolution rates (RR) of {original['RR_capo']:.1%} "
        f"for CAPO and {original['RR_grpo']:.1%} for GRPO. The difference was {100 * original['diff']:+.1f} pp "
        f"with a scenario-resampled 95% CI of [{100 * lo:+.1f}, {100 * hi:+.1f}].", "",
        "| Checkpoint | Instance gate | IDs off reference |", "|---|---|---|",
    ]
    for label, gate in report["gate_instances"].items():
        status = "pass" if gate["pass"] else "fail"
        detail = gate.get("n_ids_off_reference", gate.get("reason"))
        lines.append(f"| {label} | {status} | {detail} |")
    result = report["A"]
    if "not_computed" in result:
        lines.extend(["", f"Paired comparison unavailable ({result['not_computed']})."])
        return "\n".join(lines) + "\n"

    means = {arm: np.mean(list(seeds.values())) for arm, seeds in result["seed_RR"].items()}
    lines.extend([
        "", f"On the shared instances CAPO RR is {means['CAPO']:.1%} and GRPO RR is {means['GRPO']:.1%}.", "",
        "| Paired comparison | CAPO minus GRPO [95% CI] |", "|---|---|",
        f"| RR, scenarios | {interval(result['id_bootstrap_RR'])} |",
        f"| RR, seeds and scenarios | {interval(result['two_stage_RR'])} |",
        f"| Diagnosis accuracy (DA), seeds and scenarios | {interval(result['two_stage_DA'])} |",
        f"| Easy and Medium RR, seeds and scenarios | {interval(result['two_stage_RR_easy_medium'])} |",
        "", f"The exact one-sided seed permutation p is {result['permutation']['p']:g} "
        f"over {result['permutation']['n_splits']} splits. CAPO has higher RR in "
        f"{result['pairs']['n_pairs_capo_higher']} of {result['pairs']['n_pairs']} seed pairs.", "",
        "| CAPO seed | GRPO seed | Only CAPO resolves | Only GRPO resolves |", "|---|---|---|---|",
    ])
    for row in result["pairs"]["rows"]:
        lines.append(f"| {row['capo']} | {row['grpo']} | {row['only_capo']} | {row['only_grpo']} |")
    return "\n".join(lines) + "\n"


def selftest():
    rng = np.random.default_rng(0)
    Ma = (rng.random((3, 300)) < 0.5).astype(int)
    r0 = two_stage_paired(Ma, Ma.copy(), np.random.default_rng(1), n=2000)
    assert r0["diff"] == 0 and r0["ci_lo"] <= 0 <= r0["ci_hi"], r0
    hi = np.ones((3, 300), dtype=int)
    lo = (np.random.default_rng(2).random((3, 300)) < 0.1).astype(int)
    r1 = two_stage_paired(hi, lo, np.random.default_rng(1), n=2000)
    assert r1["ci_lo"] > 0 and word(r1) == "higher", r1
    assert abs(seed_permutation_p([0.9, 0.8, 0.9], [0.1, 0.2, 0.1])["p"] - 0.05) < 1e-12
    assert seed_permutation_p([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])["p"] == 1.0

    evaluations = {}
    for label, checkpoint in PART_A.items():
        records = []
        for sid in IDS:
            records.append({
                "scenario_id": sid, "scenario_fingerprint": sid, "difficulty": "easy",
                "actions": [], "end_time": 1, "injector_faults_at_end": [], "done_reason": "done",
                "resolved": True, "steps": 1, "diag_correct": True, "diag_action_count": 0,
            })
        evaluations[label] = Ev(f"A:{label}", {
            "records": records, "adapter": "_".join(checkpoint),
            "eval_flags": {"stable_scenario_hash": True, "log_episode_detail": True},
        })
    assert not any(instance_gate(evaluations)[0].values())
    evaluations["grpo_s123"].recs[IDS[0]]["scenario_fingerprint"] = "different"
    evaluations["capo_s7"].d.pop("eval_flags")
    report = paired_readout(evaluations)
    assert report["gate_instances"]["A:grpo_s123"]["ids_off_reference"] == [IDS[0]]
    assert not report["gate_instances"]["A:capo_s7"]["pass"]
    assert report["A"]["arms"] == {"CAPO": ["s42", "s123"], "GRPO": ["s42", "s7"]}
    assert report["A"]["pairs"]["n_pairs"] == 4
    assert report["A"]["id_bootstrap_RR"]["diff"] == 0
    assert report["A"]["permutation"]["p"] == 1
    print("paired_seeds_readout selftest passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=PAIRED_DIR,
                        help="directory containing the six paired checkpoint directories")
    parser.add_argument("--out-dir", type=Path, help="save paired_seeds_readout.json and PAIRED_SEEDS_READOUT.md")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    report = readout(args.runs_dir)
    markdown = render(report)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "paired_seeds_readout.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / "PAIRED_SEEDS_READOUT.md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    if "not_computed" in report["A"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
