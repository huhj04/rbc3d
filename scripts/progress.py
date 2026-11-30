#!/usr/bin/env python3
"""Progress of a running (or stopped) case: simulated time, time step, speed, and an
estimate of the wall-clock time still needed to reach t_end.

Usage: python3 scripts/progress.py case.in
Reads run_dir and t_end from the input file, the time series in run_dir/timeseries, and
the 'time per step' figures in run_dir/log/run.log.
"""
import os
# Login nodes limit the threads per user; numpy's OpenBLAS would otherwise start one thread per
# core (64+) and fail with "pthread_create failed ... Resource temporarily unavailable".
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import os, re, sys
import numpy as np
def load_series(fn):
    """Time series rows, skipping comments and any incomplete line (a running job may be in the
    middle of writing one): keeps the rows with the most common number of columns."""
    rows = []
    for line in open(fn):
        if line.startswith("#") or not line.strip():
            continue
        try:
            rows.append([float(x) for x in line.split()])
        except ValueError:
            continue
    if not rows:
        return np.zeros((0, 1))
    lens = [len(r) for r in rows]
    n = max(set(lens), key=lens.count)
    return np.array([r for r in rows if len(r) == n], ndmin=2)


if len(sys.argv) < 2:
    sys.exit(__doc__)
P = {}
for line in open(sys.argv[1]):
    s = line.split("#")[0]
    if "=" in s:
        k, v = s.split("=", 1); P[k.strip()] = v.strip()
run_dir, t_end = P.get("run_dir", "run"), float(P.get("t_end", 200))

ts = os.path.join(run_dir, "timeseries", "nusselt.dat")
if not os.path.exists(ts):
    sys.exit(f"no time series yet at {ts}")
d = load_series(ts)
t, dt = d[-1, 0], d[-50:, 5].mean()

# progress lines: "step N t=... (S s)" -> wall seconds per step within the current job
steps, secs = [], []
for line in open(os.path.join(run_dir, "log", "run.log")):
    if line.startswith("==== rbc"):            # a new job started: restart the rate estimate
        steps, secs = [], []
    m = re.match(r"step (\d+) .*\((\d+) s\)", line)
    if m:
        steps.append(int(m.group(1))); secs.append(int(m.group(2)))
status = open(os.path.join(run_dir, "STATUS")).read().split("\n")[0] if os.path.exists(os.path.join(run_dir, "STATUS")) else "running (no STATUS yet)"
print(f"run_dir      : {run_dir}")
print(f"status       : {status}")
print(f"time         : t = {t:.4g} of t_end = {t_end:g}  ({100 * t / t_end:.1f} %)")
print(f"time step    : dt ~ {dt:.3e} (mean of the last 50 samples)")
print(f"latest Nu    : hot {d[-1, 1]:.4f}, cold {d[-1, 2]:.4f}, vol {d[-1, 3]:.4f}")
if len(steps) >= 2 and steps[-1] > steps[0]:
    sps = (secs[-1] - secs[0]) / (steps[-1] - steps[0])
    left = max(0.0, t_end - t) / dt * sps / 3600
    print(f"speed        : {sps:.3g} s per step  ->  {dt / sps * 3600:.3g} free-fall times per hour")
    print(f"still needed : ~{left:.1f} h of wall time  (~{left / 47.5:.1f} jobs of 48 h)")
else:
    print("speed        : not enough progress lines yet (one every 1000 steps)")
