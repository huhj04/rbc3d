#!/usr/bin/env python3
"""Plot the horizontally averaged temperature profile <T>(z).
Usage: python3 plot_profile.py run_dir/profiles/Tz_final.dat [out.png] [--show]   (--show: interactive window too)"""
import os
# Login nodes limit the threads per user; numpy's OpenBLAS would otherwise start one thread per
# core (64+) and fail with "pthread_create failed ... Resource temporarily unavailable".
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, numpy as np, matplotlib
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
fn = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else fn.rsplit(".", 1)[0] + ".png"
title = open(fn).readline().strip("# \n")
z, T = np.loadtxt(fn, unpack=True)
ifaces = []
for line in open(fn):
    if line.startswith("# interfaces") and "top):" in line:
        v = [float(w) for w in line.split("top):")[1].split()]; ifaces = list(zip(v[0::2], v[1::2]))
if abs(T[0] - 1.0) > 1e-9 or abs(T[-1]) > 1e-9:      # files from older versions: convert to 0..1
    T = (T - T[-1]) / (T[0] - T[-1])
fig, ax = plt.subplots(figsize=(4.5, 6))
ax.plot(T, z, "-", lw=1.2, color="C3", label="$\\langle T\\rangle_A(z)$")
ax.plot(T, z, ".", ms=2.5, color="C3", alpha=0.6, label="grid points")
ax.plot([T[0], T[-1]], [z[0], z[-1]], "k--", lw=0.8, label="linear (uniform stack)")
for zb, zt in ifaces:                       # interfaces: dotted line; plates: shaded band
    if zt - zb > 1e-12: ax.axhspan(zb, zt, color="0.6", alpha=0.5, lw=0)
    else: ax.axhline(zb, color="0.4", lw=0.6, ls=":")
ax.set_xlabel("T  (1 = bottom plate, 0 = top plate)"); ax.set_xlim(-0.02, 1.02); ax.set_ylabel("z / H"); ax.set_title(title, fontsize=8); ax.legend()
fig.tight_layout(); fig.savefig(out, dpi=300)
print("wrote", out)
if SHOW:
    plt.show()
