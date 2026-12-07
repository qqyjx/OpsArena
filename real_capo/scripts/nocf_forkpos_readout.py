#!/usr/bin/env python3
"""Reproduce the Table 4 fork-position control.

Compare CAPO minus the control at episode 500 on scenario ids 0780 through
1079. Include CAPO seeds 42, 123 and 7. Gate 1 requires a control evaluation,
adapter movement and at least one non-empty update with positive mean KL.
Gate 2 requires that fewer than 90% of episodes diagnose at every step and
that fewer than 90% never diagnose. Exclude seeds that fail either gate.
Report each evaluated seed. With fewer than two passing control seeds, report
the arm as degenerate and skip the comparison.

For the primary bootstrap, draw seeds with replacement, then scenarios within
each drawn seed with replacement. For the secondary bootstrap, pool the
records within each arm and draw records with replacement. Sample each arm
independently in both bootstraps. Use 10,000 resamples and a single NumPy
default_rng(42). Compute resolution rate (RR) then diagnosis accuracy (DA)
for the primary bootstrap, then repeat that order for the pooled bootstrap.
Report the 2.5th and 97.5th percentiles. Read the difference as higher if the
interval is above zero, lower if it is below zero, and otherwise indistinguishable.
"""
if __package__:
    from . import nocf_traj_readout as trajectory
else:
    import nocf_traj_readout as trajectory


def collapse_gate(gate, policy):
    gate["gate1"] = gate["valid"]
    gate["gate2"] = False
    if policy is not None:
        always = policy["share_diagnose_every_step"]
        never = policy["share_no_diagnose"]
        gate["share_diagnose_every_step"] = always
        gate["share_no_diagnose"] = never
        gate["gate2"] = always < 0.90 and never < 0.90
    gate["valid"] = gate["gate1"] and gate["gate2"]


def selftest():
    trajectory.selftest()
    for always, never, passes in ((0.1, 0.89, True), (0.90, 0.1, False), (0.1, 0.90, False)):
        gate = {"valid": True}
        collapse_gate(gate, {"share_diagnose_every_step": always, "share_no_diagnose": never})
        assert gate["valid"] == passes


if __name__ == "__main__":
    trajectory.run("nocf_forkpos_readout", "fork_positions", "Fork-position control", __doc__,
                   collapse_gate, selftest)
