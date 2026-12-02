"""Random-action policy for CPU smoke tests of the evaluation entry point (no LLM)."""
import random

from simulator.actions import Action, ActionType

_TYPES = [ActionType.DIAGNOSE, ActionType.RESTART, ActionType.ROLLBACK, ActionType.NOOP]


class RandomPolicy:
    def __init__(self, seed: int = 0):
        self._seed = seed
        self._rng = random.Random(seed)

    def reset(self):
        self._rng = random.Random(self._seed)

    def act(self, obs) -> Action:
        services = sorted(obs.metrics)
        t = self._rng.choice(_TYPES)
        if t == ActionType.NOOP:
            return Action(ActionType.NOOP)
        return Action(t, self._rng.choice(services))
