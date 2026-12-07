#!/usr/bin/env python3
"""Measure instance noise in the original seed-42 CAPO and GRPO records.

Pair the two evaluation processes by scenario ID within each method. Count the
IDs whose resolved status changed. Divide by the number of paired IDs to get
the flip share. Compute resolution rate (RR) in each process using all its
records and then each difficulty separately. Report the absolute gap between
the two overall rates. Count matching target services by comparing
true_root_cause for each ID. Count resolved-status flips in that subset.
"""

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def index_records(records):
    by_id = {}
    for record in records:
        sid = record["scenario_id"]
        if sid in by_id:
            raise ValueError(f"Duplicate scenario ID: {sid}")
        if not isinstance(record["resolved"], bool):
            raise ValueError(f"Expected a boolean resolved status for {sid}")
        by_id[sid] = record
    return by_id


def resolution_rates(records):
    by_difficulty = defaultdict(list)
    for record in records:
        by_difficulty[record["difficulty"]].append(record["resolved"])
    return {
        "rr": sum(r["resolved"] for r in records) / len(records),
        "rr_by_difficulty": {
            level: sum(statuses) / len(statuses)
            for level, statuses in sorted(by_difficulty.items())
        },
    }


def read_records(directory, method, process):
    path = directory / f"{method}_s42_{process}.json"
    return json.loads(path.read_text(encoding="utf-8"))["records"]


def compare(first_records, second_records):
    first = index_records(first_records)
    second = index_records(second_records)
    if not first or first.keys() != second.keys():
        raise ValueError("Both processes must contain the same nonempty set of IDs")
    flips = {sid for sid in first if first[sid]["resolved"] != second[sid]["resolved"]}
    same_target = {
        sid for sid in first if first[sid]["true_root_cause"] == second[sid]["true_root_cause"]
    }
    first_rates = resolution_rates(first_records)
    second_rates = resolution_rates(second_records)
    return {
        "n_ids": len(first),
        "resolved_flips": len(flips),
        "resolved_flip_share": len(flips) / len(first),
        "first": first_rates,
        "second": second_rates,
        "rr_absolute_gap": abs(first_rates["rr"] - second_rates["rr"]),
        "same_target_ids": len(same_target),
        "same_target_resolved_flips": len(flips & same_target),
    }


def render(report):
    lines = [
        "# Instance noise in the original records", "",
        "| Method | Flips / IDs | Flip share | First RR | Second RR | Absolute gap (pp) "
        "| IDs with same target | Flips among those IDs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, row in report.items():
        lines.append(
            f"| {method.upper()} | {row['resolved_flips']}/{row['n_ids']} "
            f"| {row['resolved_flip_share']:.1%} | {row['first']['rr']:.1%} "
            f"| {row['second']['rr']:.1%} | {100 * row['rr_absolute_gap']:.1f} "
            f"| {row['same_target_ids']} | {row['same_target_resolved_flips']} |"
        )
    lines.extend(["", "| Method | Process | Difficulty | RR |", "|---|---|---|---:|"])
    for method, row in report.items():
        for process in ("first", "second"):
            for level, rate in row[process]["rr_by_difficulty"].items():
                lines.append(f"| {method.upper()} | {process} | {level} | {rate:.1%} |")
    return "\n".join(lines) + "\n"


def selftest():
    def record(sid, difficulty, target, resolved):
        return dict(scenario_id=sid, difficulty=difficulty, true_root_cause=target, resolved=resolved)

    first = [record("a", "easy", "db", True), record("b", "hard", "api", True),
             record("c", "hard", "db", False)]
    second = [record("b", "hard", "db", False), record("c", "hard", "db", False),
              record("a", "easy", "db", False)]
    assert compare(first, second) == {
        "n_ids": 3, "resolved_flips": 2, "resolved_flip_share": 2 / 3,
        "first": {"rr": 2 / 3, "rr_by_difficulty": {"easy": 1, "hard": 0.5}},
        "second": {"rr": 0, "rr_by_difficulty": {"easy": 0, "hard": 0}},
        "rr_absolute_gap": 2 / 3, "same_target_ids": 2, "same_target_resolved_flips": 1,
    }
    print("instance_noise_check selftest passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-dir", type=Path, default=ROOT / "results" / "instance_noise")
    parser.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "opsarena-readouts")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return

    report = {}
    for method in ("capo", "grpo"):
        first = read_records(args.records_dir, method, "first")
        second = read_records(args.records_dir, method, "second")
        report[method] = compare(first, second)
    markdown = render(report)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "instance_noise_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "INSTANCE_NOISE_CHECK.md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")


if __name__ == "__main__":
    main()
