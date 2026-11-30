#!/usr/bin/env python3
"""Per-cell results of a stacked run: each cell's own Nusselt number, its share of the total
temperature difference, its effective Rayleigh number, and the heat flux through every interface.

Reads run_dir/timeseries/cells.dat and ra_eff.dat (written by the solver every timeseries_every
steps) and writes run_dir/cells.png.  With t_start, it also prints time averages from t_start on
(with a batch-means standard error), ready for a Nu-Ra plot of every cell.

Usage: python3 scripts/plot_cells.py run_dir [t_start] [--show]   (--show: interactive window too)

cells.dat columns: t, then 5 per cell (bottom to top):
  T_bottom T_top   area-mean temperature of the cell's bottom and top face (1 = hot plate, 0 = cold)
  q_bottom q_top   heat flux through those faces / conductive flux of the whole stack
                   (cell 1 q_bottom = Nu_hot, top cell q_top = Nu_cold)
  Nu_cell          mean flux / the cell's own conductive flux k_c (T_bottom - T_top) / H
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import numpy as np, matplotlib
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

if len(sys.argv) < 2:
    sys.exit(__doc__)
rd = sys.argv[1]; t0 = float(sys.argv[2]) if len(sys.argv) > 2 else None
fc = os.path.join(rd, "timeseries", "cells.dat")
if not os.path.exists(fc):
    sys.exit(f"no {fc}: it is written by solver version 0.4 and later")
d = load_series(fc)
r = load_series(os.path.join(rd, "timeseries", "ra_eff.dat"))
t = d[:, 0]; N = (d.shape[1] - 1) // 5
col = lambda c, q: d[:, 1 + 5 * c + q]

fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
for c in range(N):
    ax[0].plot(t, col(c, 4), lw=1, label=f"cell {c + 1}")
    ax[1].plot(t, col(c, 0) - col(c, 1), lw=1, label=f"cell {c + 1}")
for p in range(N - 1):          # interface p+1: flux leaving cell p+1 at the top, entering cell p+2
    ax[2].plot(t, col(p, 3), lw=1, label=f"interface {p + 1} (top of cell {p + 1})")
ax[2].plot(t, col(0, 2), "k", lw=0.8, label="hot plate (Nu_hot)")
ax[2].plot(t, col(N - 1, 3), "k--", lw=0.8, label="cold plate (Nu_cold)")
ax[0].set_ylabel("Nu of each cell"); ax[1].set_ylabel("$\\Delta T$ of each cell\n(fraction of total)")
ax[1].axhline(1.0 / N, color="0.5", lw=0.6, ls=":")
ax[2].set_ylabel("heat flux / stack\nconduction flux"); ax[2].set_xlabel("t (free-fall units)")
for a in ax: a.legend(fontsize=7, ncol=2)
if t0 is not None:
    for a in ax: a.axvline(t0, color="k", ls=":")
fig.tight_layout(); out = os.path.join(rd, "cells.png"); fig.savefig(out, dpi=150); print("wrote", out)

if t0 is not None:
    m = t >= t0; mr = r[:, 0] >= t0
    def avg(x):
        x = x[m] if len(x) == len(m) else x
        n = len(x); nb = 10
        if n < 2 * nb: return x.mean(), float("nan")
        bm = x[: n // nb * nb].reshape(nb, -1).mean(1)
        return x.mean(), bm.std(ddof=1) / np.sqrt(nb)
    print(f"time averages for t >= {t0}  ({m.sum()} samples)")
    print(" cell   Nu_cell            dT_cell (of total)   Ra_eff")
    for c in range(N):
        nu, enu = avg(col(c, 4)); dt_, edt = avg(col(c, 0) - col(c, 1))
        ra = r[mr, 1 + c].mean()
        print(f" {c + 1:4d}   {nu:.4f} +/- {enu:.4f}   {dt_:.4f} +/- {edt:.4f}    {ra:.4g}")
    for p in range(N - 1):
        q, eq = avg(col(p, 3))
        print(f" interface {p + 1}: heat flux / stack conduction flux = {q:.4f} +/- {eq:.4f}")
if SHOW:
    plt.show()
