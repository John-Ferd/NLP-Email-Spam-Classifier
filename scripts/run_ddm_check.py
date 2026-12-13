"""Characterise the DDM detector on simulated error streams with known truth.

False-alarm rate: fraction of 100 stationary 3,000-step streams (constant error
rate) that raise at least one drift flag. Detection delay: samples from an abrupt
5% -> 40% error jump (at step 1,500) to the first flag, over 100 runs.

Writes artifacts/ddm_check.json. No data download needed.
"""
import numpy as np
from _common import parse_args

from spamguard.drift import DDM
from spamguard.pipeline import save_json

parse_args(__doc__)
RUNS, N, CHANGE = 100, 3000, 1500


def flags(stream):
    ddm = DDM()
    return [i for i, e in enumerate(stream) if ddm.update(int(e)) == "drift"]


false_alarm = {}
for rate in (0.01, 0.02, 0.05, 0.10):
    hits = sum(bool(flags(np.random.default_rng(s).random(N) < rate)) for s in range(RUNS))
    false_alarm[str(rate)] = hits / RUNS

delays, early, missed = [], 0, 0
for s in range(RUNS):
    rng = np.random.default_rng(10_000 + s)
    stream = np.concatenate([rng.random(CHANGE) < 0.05, rng.random(N - CHANGE) < 0.40])
    f = flags(stream)
    after = [i for i in f if i >= CHANGE]
    early += any(i < CHANGE for i in f)
    if after:
        delays.append(after[0] - CHANGE)
    else:
        missed += 1

save_json({
    "runs": RUNS, "stream_length": N,
    "stationary_false_alarm_rate_by_error_rate": false_alarm,
    "abrupt_5_to_40pct": {"change_at": CHANGE, "median_delay": float(np.median(delays)),
                          "p90_delay": round(float(np.percentile(delays, 90)), 1),
                          "runs_with_flag_before_change": early, "missed": missed},
}, "ddm_check.json")
