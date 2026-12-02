"""CPU test: trajectory_sample_positions in run_episode.

Run: python -m pytest real_capo/tests/test_trajectory_sample_positions.py
"""
from types import SimpleNamespace

import pytest

import real_capo.core.capo_rollout as cr
from real_capo.core.capo_algorithm import CapoConfig, select_fork_points


def _fake_main(entropies, fix_idx, resolved=True):
    n = len(entropies)
    steps = [
        SimpleNamespace(action_entropy=e, action=SimpleNamespace(action_type=None, service_id=None, parameters={}), observation=None)
        for e in entropies
    ]
    return SimpleNamespace(
        steps=steps, checkpoints=list(range(n)), resolved=resolved, resolve_step=n,
        collateral=0.0, fix_step_index=fix_idx, true_rootcause_services=[],
    )


@pytest.fixture
def patch_main(monkeypatch):
    def _set(main):
        monkeypatch.setattr(cr, "rollout_main", lambda *a, **k: main)
    return _set


def _forks(cfg):
    return [f.t_star for f in cr.run_episode(None, None, "s", cfg).forks]


ENT = [0.1, 0.9, 0.3, 0.8, 0.2, 0.7, 0.05, 0.6]  # 8 steps


def test_capo_forks_matches_capo_branch_loop(patch_main):
    patch_main(_fake_main(ENT, fix_idx=6))
    base = dict(M=3, K=0, include_fix_fork=True, t_max_steps=20)
    capo = _forks(CapoConfig(**base))
    nocf = CapoConfig(**base, trajectory_only=True, trajectory_sample_positions="capo_forks")
    res = cr.run_episode(None, None, "s", nocf)
    assert [f.t_star for f in res.forks] == capo == sorted(set(select_fork_points(ENT, 3)) | {6})
    assert len(capo) == 4
    assert all(f.cf_scores == [] and f.advantage == res.main_score for f in res.forks)


def test_capo_forks_fix_already_selected_and_no_fix(patch_main):
    patch_main(_fake_main(ENT, fix_idx=1))  # step 1 is already top-3
    cfg = CapoConfig(M=3, K=0, include_fix_fork=True, t_max_steps=20, trajectory_only=True,
                     trajectory_sample_positions="capo_forks")
    assert _forks(cfg) == [1, 3, 5]
    patch_main(_fake_main(ENT, fix_idx=-1, resolved=False))
    assert _forks(cfg) == [1, 3, 5]


def test_capo_forks_short_trajectory(patch_main):
    patch_main(_fake_main([0.5, 0.4], fix_idx=1))
    cfg = CapoConfig(M=3, K=0, include_fix_fork=True, t_max_steps=20, trajectory_only=True,
                     trajectory_sample_positions="capo_forks")
    assert _forks(cfg) == [0, 1]


def test_all_steps_one_sample_per_step(patch_main):
    patch_main(_fake_main(ENT, fix_idx=6))
    cfg = CapoConfig(M=3, K=0, include_fix_fork=True, t_max_steps=20, trajectory_only=True,
                     trajectory_sample_positions="all_steps")
    assert _forks(cfg) == list(range(len(ENT)))


def test_missing_key_equals_all_steps(patch_main):
    patch_main(_fake_main(ENT, fix_idx=6))
    cfg = CapoConfig(**{"M": 0, "K": 0, "trajectory_only": True, "t_max_steps": 20})
    assert cfg.trajectory_sample_positions == "all_steps"
    assert _forks(cfg) == list(range(len(ENT)))


def test_negative_control_wrong_expectation_fails(patch_main):
    # capo_forks must NOT return every step; this guards the other tests.
    patch_main(_fake_main(ENT, fix_idx=6))
    cfg = CapoConfig(M=3, K=0, include_fix_fork=True, t_max_steps=20, trajectory_only=True,
                     trajectory_sample_positions="capo_forks")
    assert _forks(cfg) != list(range(len(ENT)))
