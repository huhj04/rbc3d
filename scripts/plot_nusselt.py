#!/usr/bin/env python3
"""Plot Nu_hot, Nu_cold, Nu_vol vs time and the effective Ra of each cell.
Usage: python3 plot_nusselt.py run_dir [t_start_for_average] [--show]
--show also opens an interactive window (zoom, pan, read off values) besides writing nusselt.png."""
import os
# Login nodes limit the threads per user; numpy's OpenBLAS would otherwise start one thread per
# core (64+) and fail with "pthread_create failed ... Resource temporarily unavailable".
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, os, numpy as np, matplotlib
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

# --show: also open an interactive window (zoom, pan, read values); default: save the PNG only.
# Without a display (a cluster login node without X forwarding) it falls back to the PNG.
SHOW = "--show" in sys.argv
if SHOW:
    sys.argv.remove("--show")
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("--show: no display available here; writing the PNG only")
        SHOW = False
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
rd = sys.argv[1]; t0 = float(sys.argv[2]) if len(sys.argv) > 2 else None
d = load_series(os.path.join(rd, "timeseries", "nusselt.dat"))
r = load_series(os.path.join(rd, "timeseries", "ra_eff.dat"))
fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
for c, lab in zip((1, 2, 3), ("Nu hot plate", "Nu cold plate", "Nu volume")):
    ax[0].plot(d[:, 0], d[:, c], lw=1, label=lab)
ax[0].set_ylabel("Nu"); ax[0].legend()
for c in range(1, r.shape[1]):
    ax[1].plot(r[:, 0], r[:, c], lw=1, label=f"cell {c}")
ax[1].set_ylabel("effective Ra"); ax[1].set_xlabel("t (free-fall units)"); ax[1].legend()
if t0 is not None:
    m = d[:, 0] >= t0
    for c, lab in zip((1, 2, 3), ("hot", "cold", "vol")):
        x = d[m, c]; n = len(x); nb = 10; bm = x[: n // nb * nb].reshape(nb, -1).mean(1)
        print(f"Nu_{lab}: mean {x.mean():.4f}  +/- {bm.std(ddof=1)/np.sqrt(nb):.4f} (batch-means std. error), t >= {t0}")
    ax[0].axvline(t0, color="k", ls=":")
fig.tight_layout(); out = os.path.join(rd, "nusselt.png"); fig.savefig(out, dpi=150); print("wrote", out)
if SHOW:
    plt.show()
