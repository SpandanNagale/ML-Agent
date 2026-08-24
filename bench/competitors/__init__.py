"""Competitor implementations. Each module exposes a `run()` function with the
signature documented in bench/competitors/base.py; bench/worker.py dispatches
to it by name via the REGISTRY below."""
from bench.competitors import agent_competitor, autogluon_competitor, dumb_baseline, flaml_competitor, sensible_baseline

REGISTRY = {
    "dumb_baseline": dumb_baseline.run,
    "sensible_baseline": sensible_baseline.run,
    "autogluon": autogluon_competitor.run,
    "flaml": flaml_competitor.run,
    "agent": agent_competitor.run,
}
