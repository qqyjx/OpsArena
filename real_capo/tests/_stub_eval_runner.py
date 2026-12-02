"""Run an eval_baseline.py source on CPU with a scripted policy (no model, no GPU).

Usage: python _stub_eval_runner.py <eval_baseline source file> <eval_baseline args...>
The source is executed as if it were real_capo/scripts/eval_baseline.py, so REPO paths resolve.
`torch`, `transformers` and `peft` are stubbed; `LLMPolicy` is replaced by ScriptedPolicy, which depends only on
the observation (service error rates), so two sources can be compared record by record.
"""
import hashlib
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

import contextlib  # noqa: E402

th = types.ModuleType("torch")
th.no_grad = contextlib.nullcontext
th.manual_seed = lambda *a, **k: None
th.bfloat16 = None
th.use_deterministic_algorithms = lambda *a, **k: None
sys.modules["torch"] = th

tr = types.ModuleType("transformers")


class _Tok:
    pad_token = "x"
    eos_token = "x"

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()


class _Model:
    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()

    def eval(self):
        return self


tr.AutoTokenizer = _Tok
tr.AutoModelForCausalLM = _Model
sys.modules["transformers"] = tr
pf = types.ModuleType("peft")
pf.PeftModel = _Model
sys.modules["peft"] = pf

from simulator.actions import Action, ActionType  # noqa: E402
import real_capo.core.llm_policy as lp  # noqa: E402


class ScriptedPolicy:
    def __init__(self, *a, **k):
        self.t = 0

    def reset(self):
        self.t = 0

    def act(self, obs):
        m = obs.metrics
        svcs = sorted(m)
        tgt = max(svcs, key=lambda s: (m[s]["error_rate"], m[s]["latency_p99"], s))
        v = int(hashlib.sha1(",".join(svcs).encode()).hexdigest(), 16) % 4
        t = self.t
        self.t += 1
        if t == 0:
            return Action(ActionType.DIAGNOSE, tgt)
        if t == 1:
            return Action(ActionType.NOOP) if v == 0 else Action(ActionType.RESTART, tgt)
        if t == 2:
            return Action(ActionType.RESTART, tgt)
        if t % 3 == 0:
            return Action(ActionType.SCALE, svcs[t % len(svcs)], {"delta": 10})
        if t % 3 == 1:
            return Action(ActionType.DIAGNOSE, svcs[(t + v) % len(svcs)])
        return Action(ActionType.NOOP)


lp.LLMPolicy = ScriptedPolicy
lp.make_hf_generate = lambda *a, **k: None

src_path = Path(sys.argv[1])
script = str(REPO / "real_capo" / "scripts" / "eval_baseline.py")
sys.argv = [script] + sys.argv[2:]
g = {"__name__": "__main__", "__file__": script}
exec(compile(src_path.read_text(), script, "exec"), g)
