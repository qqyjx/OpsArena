"""RQ2 helper: empirical information-gain computation for Theorem 1 validation.

Paper's Theorem 1 claim (restricted to diagnostic actions):
  A^cf(s_t, a_t) = c_IG(s_t) · ΔIG(a_t | s_t) + ε

So empirically, over many (state, action) pairs, we should observe a
strong positive Pearson correlation ρ(A^cf, ΔIG) — paper reports 0.91
on DIAGNOSE (its V_rem=0 slice), 0.78 pooled.

To compute empirical IG we need:
  - A posterior over root causes P(r | o_≤t)
  - How it updates after observing o_{t+1}

Since OpsArena's `Simulator` does not expose an explicit posterior, we
proxy it via a discrete Bayesian filter over fault hypotheses:

  - Prior: uniform over the set of fault types in the current scenario's
    architecture
  - Likelihood: `p(alerts_at_t+1 | fault=r)` estimated from the
    one-step impact vector of each fault candidate under a cached rollout
  - Posterior: Bayes rule

When fault-type enumeration is unavailable, we fall back to an entropy
of the *action distribution* as a weaker proxy (worse signal but
non-trivial for ablation purposes).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

from simulator.faults import FaultType  # noqa: E402


@dataclass
class PosteriorState:
    """Discrete posterior over root-cause candidates."""
    candidates: List[str]
    logp: np.ndarray  # log-probs, shape [N]

    @property
    def p(self) -> np.ndarray:
        return np.exp(self.logp - self.logp.max())

    @property
    def p_normalized(self) -> np.ndarray:
        p = self.p
        return p / p.sum()

    @property
    def entropy(self) -> float:
        p = self.p_normalized
        return float(-np.sum(p * np.log(p + 1e-12)))


def uniform_prior(candidate_faults: Sequence[str]) -> PosteriorState:
    if not candidate_faults:
        candidate_faults = [ft.value for ft in FaultType]
    n = len(candidate_faults)
    return PosteriorState(candidates=list(candidate_faults), logp=np.full(n, -np.log(n)))


def update_posterior(
    prev: PosteriorState,
    observation: Any,
    likelihood_fn,
) -> PosteriorState:
    """Bayesian update.

    `likelihood_fn(observation, candidate)` returns a scalar likelihood
    (higher = more consistent with candidate). Caller supplies this; a
    cheap default is `default_alert_likelihood`."""
    ls = np.array(
        [likelihood_fn(observation, c) for c in prev.candidates],
        dtype=np.float64,
    )
    ls = np.maximum(ls, 1e-12)
    log_posterior = prev.logp + np.log(ls)
    log_posterior -= log_posterior.max()
    return PosteriorState(candidates=prev.candidates, logp=log_posterior)


def default_alert_likelihood(observation: Any, candidate: str) -> float:
    """Likelihood that the candidate fault type matches the observation.

    Uses BOTH alerts AND service metrics (alerts alone are too sparse for
    OpsArena's anomaly threshold, leaving the posterior degenerate). Each
    fault type has a metric signature that gives a continuous likelihood.
    """
    # Metric signatures per fault type — empirical, derived from
    # experiments/core/simulator/faults.py fault-injection effects.
    metric_signatures = {
        "MEMORY_LEAK":      [("mem_util", 0.7, 1.0)],         # mem_util high
        "CPU_SPIKE":        [("cpu_util", 0.7, 1.0)],         # cpu_util high
        "NETWORK_LATENCY":  [("latency_p99", 200.0, 5000.0)], # latency high
        "DNS_FAILURE":      [("error_rate", 0.1, 1.0)],       # error_rate high
        "DEADLOCK":         [("queue_depth", 5.0, 100.0),
                            ("latency_p99", 200.0, 5000.0)],
        "CERT_EXPIRY":      [("error_rate", 0.1, 1.0)],
        "DISK_FULL":        [("mem_util", 0.7, 1.0)],
        "PACKET_LOSS":      [("error_rate", 0.05, 1.0),
                            ("latency_p99", 200.0, 5000.0)],
        "CONFIG_ERROR":     [("error_rate", 0.05, 1.0)],
        "DEPENDENCY_FAILURE":[("error_rate", 0.1, 1.0)],
        "RACE_CONDITION":   [("error_rate", 0.05, 0.5)],
        "RESOURCE_CONTENTION":[("cpu_util", 0.6, 1.0),
                              ("latency_p99", 100.0, 1000.0)],
        "DEFAULT":          [("error_rate", 0.05, 1.0)],
    }
    sig = metric_signatures.get(candidate.upper(), metric_signatures["DEFAULT"])

    metrics = getattr(observation, "metrics", {}) or {}
    if not metrics:
        return 0.1

    # Take max over services: any service hitting the signature region gives
    # high likelihood for this candidate.
    best_score = 0.0
    for svc_id, m in metrics.items():
        svc_score = 1.0
        for metric_name, lo, hi in sig:
            v = float(m.get(metric_name, 0.0) or 0.0)
            if v >= lo:
                # Map [lo, hi] -> [0.6, 1.0] (softer than binary; gives gradient for IG)
                frac = min(1.0, (v - lo) / max(hi - lo, 1e-6))
                svc_score *= 0.6 + 0.4 * frac
            else:
                # Below threshold: low but non-zero (so posterior stays differentiable)
                svc_score *= 0.05 + 0.55 * (v / max(lo, 1e-6))
        best_score = max(best_score, svc_score)

    # Boost by alert match (keep old logic as additional signal).
    alerts = getattr(observation, "alerts", None) or []
    keyword_map = {
        "MEMORY_LEAK": ["memory", "oom", "heap", "mem"],
        "CPU_SPIKE": ["cpu", "throttle", "saturation"],
        "NETWORK_LATENCY": ["latency", "timeout", "slow", "network"],
        "DNS_FAILURE": ["dns", "resolve", "unreachable", "error_high"],
        "DEADLOCK": ["deadlock", "hang", "stuck", "queue"],
        "CERT_EXPIRY": ["cert", "expire", "tls", "ssl"],
        "DISK_FULL": ["disk", "full", "space", "mem"],
        "PACKET_LOSS": ["packet", "loss", "drop", "error"],
        "CONFIG_ERROR": ["config", "param", "error"],
        "DEPENDENCY_FAILURE": ["dependency", "upstream", "error"],
        "RACE_CONDITION": ["race", "concurrent", "error"],
        "RESOURCE_CONTENTION": ["contention", "queue", "cpu", "saturation"],
    }
    kws = keyword_map.get(candidate.upper(), [candidate.lower()])
    alert_match = any(
        any(kw in str(a.get("message", "")).lower() for kw in kws)
        or any(kw in str(a.get("type", "")).lower() for kw in kws)
        for a in alerts
    )
    if alert_match:
        best_score *= 2.0
    return max(0.05, min(2.0, best_score))


def information_gain_between(prev: PosteriorState, posterior: PosteriorState) -> float:
    """ΔH = H[prior] - H[posterior]. Positive = action reduced uncertainty."""
    return prev.entropy - posterior.entropy


def compute_ig_advantage_pairs(
    episode_records: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Collect (A^cf, ΔIG) pairs across many forks for Theorem 1 validation.

    Expected record fields:
      - "action_type": str
      - "advantage": float (pre-normalization)
      - "delta_ig": float

    Returns {"pearson_pooled": float, "pearson_per_type": Dict[str, float],
             "n_samples": int}.
    """
    records = list(episode_records)
    if not records:
        return {"pearson_pooled": 0.0, "pearson_per_type": {}, "n_samples": 0}

    A = np.array([r["advantage"] for r in records], dtype=np.float64)
    G = np.array([r["delta_ig"] for r in records], dtype=np.float64)
    pooled = _safe_pearson(A, G)

    per_type: Dict[str, float] = {}
    types: Dict[str, List[int]] = {}
    for i, r in enumerate(records):
        types.setdefault(r["action_type"], []).append(i)
    for k, idxs in types.items():
        if len(idxs) >= 3:
            per_type[k] = _safe_pearson(A[idxs], G[idxs])

    return {
        "pearson_pooled": pooled,
        "pearson_per_type": per_type,
        "n_samples": len(records),
    }


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or x.std() < 1e-9 or y.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])
