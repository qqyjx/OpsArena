"""CPU tests for the eval entry point: stable instances, episode detail, and flags-off equality.

Run: python -m pytest real_capo/tests/test_paired_eval_flags.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).resolve().parent
OLD = TESTS / "fixtures" / "eval_baseline_pre_paired.py"
NEW = REPO / "real_capo" / "scripts" / "eval_baseline.py"
EVAL = ["--baseline", "t", "--seed", "42", "--temperature", "0.0",
        "--t-max-steps", "20", "--strict-resolution", "--gate-time-bonus", "--min-active-actions", "1"]


def _env(hashseed):
    e = dict(os.environ)
    e["PYTHONHASHSEED"] = str(hashseed)
    return e


def _fingerprints(hashseed, salted=False):
    cmd = [sys.executable, "-m", "real_capo.core.eval_instrumentation", "--fingerprints", "--num", "300"]
    if salted:
        # Negative control: put the built-in salted hash() back into the scenario generator.
        code = ("import sys, runpy; sys.path.insert(0, 'experiments'); import simulator.faults as f; "
                "f.stable_hash = hash; sys.argv = ['x', '--fingerprints', '--num', '300']; "
                "runpy.run_module('real_capo.core.eval_instrumentation', run_name='__main__')")
        cmd = [sys.executable, "-c", code]
    out = subprocess.run(cmd, cwd=REPO, env=_env(hashseed), capture_output=True, text=True, check=True).stdout
    return json.loads(out)["fingerprints"]


def _run_eval(src, extra, hashseed, tmp_path, tag, n=10):
    out = tmp_path / f"{tag}.json"
    cmd = ([sys.executable, str(TESTS / "_stub_eval_runner.py"), str(src)] + EVAL
           + ["--num-scenarios", str(n), "--output", str(out)] + extra)
    subprocess.run(cmd, cwd=REPO, env=_env(hashseed), capture_output=True, text=True, check=True)
    return json.loads(out.read_text())


def test_stable_hash_fingerprints_same_across_hashseeds():
    a, b = _fingerprints(1), _fingerprints(2)
    assert len(a) == 300 and a == b


def test_control_unstable_hash_fingerprints_differ():
    # Negative control: with the salted built-in hash(), the instances depend on PYTHONHASHSEED.
    a, b = _fingerprints(1, salted=True), _fingerprints(2, salted=True)
    assert len(a) == 300 and a != b
    assert sum(a[k] != b[k] for k in a) > 200


@pytest.mark.parametrize("n", [10, 300])
def test_flags_off_records_equal_unpatched_code(tmp_path, n):
    # 10 ids = the last 10 (all Hard); 300 ids = the full held-out set (all difficulties).
    old = _run_eval(OLD, [], 7, tmp_path, "old", n)
    new = _run_eval(NEW, [], 7, tmp_path, "new", n)
    for d in (old, new):
        d.pop("evaluated_at")
    assert new.pop("eval_flags") == {"legacy_clock_resolution": False, "log_episode_detail": False}
    assert old == new
    assert len(old["records"]) == n
    if n == 300:
        assert 0 < old["n_resolved"] < 300


def test_detail_flag_only_adds_fields(tmp_path):
    old = _run_eval(OLD, [], 7, tmp_path, "old", 300)
    new = _run_eval(NEW, ["--log-episode-detail"], 7, tmp_path, "detail", 300)
    new.pop("eval_flags")
    extra = {"actions", "end_time", "injector_faults_at_end", "done_reason", "scenario_fingerprint"}
    for r_old, r_new in zip(old["records"], new["records"]):
        assert set(r_new) - set(r_old) == extra
        assert {k: r_new[k] for k in r_old} == r_old
    assert any(r["done_reason"] == "healthy_no_fault" for r in new["records"])
    for r in new["records"]:
        assert r["done_reason"] in {"healthy_no_fault", "eval_step_cap", "max_time", "max_steps"}
        assert [a["t"] for a in r["actions"]] == list(range(len(r["actions"])))
        if r["done_reason"] == "eval_step_cap":
            assert len(r["actions"]) == 20 and not r["resolved"]


def test_both_flags_instances_independent_of_hashseed(tmp_path):
    x = _run_eval(NEW, ["--log-episode-detail"], 11, tmp_path, "s11")
    y = _run_eval(NEW, ["--log-episode-detail"], 12, tmp_path, "s12")
    for d in (x, y):
        d.pop("evaluated_at")
    assert x == y
    assert x["eval_flags"] == {"legacy_clock_resolution": False, "log_episode_detail": True}
