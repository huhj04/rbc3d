#!/usr/bin/env python3
"""High-resolution image of the temperature or the velocity in the vertical plane
through the cylinder axis (xz slice), or the whole field of a 2D rbc2d run.  Temperature is normalized: 1 = bottom plate,
0 = top plate; the colour scale runs from 0 to 1.
--field velocity colours the vertical velocity u_z and overlays streamlines of the
in-plane velocity (u_x, u_z) to show the convection roll(s); --field speed colours
|u| in the plane.

The solver stores T at cell centres.  For a smooth, fine image this script
  1. adds the boundary values (hot/cold plates, sidewall: insulating = zero
     gradient, conducting = linear profile), so the image reaches the walls,
  2. interpolates with monotone piecewise-cubic (PCHIP) interpolation onto a
     fine uniform grid (default ~1600 px across the taller side),
  3. renders at 300 dpi, optionally with isotherms.
The physical detail is still set by the simulation grid (Nt, Nr, Nz_cell,
refine); use --raw to see the actual cells.

Usage: python3 plot_xz.py run/slices/xz_final.dat [out.png] [--show]   (--show: interactive window too)
         [--px 1600] [--dpi 300] [--contours 15] [--raw] [--field T|velocity|speed|uz]
         [--cmap NAME] [--density 1.2]
"""
import os
# Login nodes limit the threads per user; numpy's OpenBLAS would otherwise start one thread per
# core (64+) and fail with "pthread_create failed ... Resource temporarily unavailable".
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, numpy as np, matplotlib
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
from scipy.interpolate import PchipInterpolator

ap = argparse.ArgumentParser()
ap.add_argument("file"); ap.add_argument("out", nargs="?")
ap.add_argument("--px", type=int, default=1600, help="pixels along the longer side of the image")
ap.add_argument("--dpi", type=int, default=300)
ap.add_argument("--contours", type=int, default=0, help="number of isotherms to draw (0 = none)")
ap.add_argument("--raw", action="store_true", help="show the raw grid cells instead of interpolating")
ap.add_argument("--field", default="T", choices=["T", "velocity", "speed", "uz"])
ap.add_argument("--cmap", default=None)
ap.add_argument("--density", type=float, default=1.2, help="streamline density (velocity plots)")
a = ap.parse_args()
out = a.out or a.file.rsplit(".", 1)[0] + ("" if a.field == "T" else "_" + a.field) + ".png"
cmap = a.cmap or {"T": "RdBu_r", "velocity": "RdBu_r", "uz": "RdBu_r", "speed": "viridis"}[a.field]

head = [l.split() for l in open(a.file) if l.startswith("#")]
t = float(head[0][head[0].index("=") + 1])
plane = "2D slot (rbc2d)" if "2D" in head[0] else "plane through the axis"
nx, nz, R, ncell = int(head[1][3]), int(head[1][6]), float(head[1][9]), int(head[1][12])
side, Tb, Tt = "insulating", 0.5 * ncell, -0.5 * ncell
if len(head) > 3 and head[2][1] == "sidewall":
    side, Tb, Tt = head[2][3], float(head[2][6]), float(head[2][9])
d = np.loadtxt(a.file)
x = d[:, 0].reshape(nz, nx)[0]; z = d[:, 1].reshape(nz, nx)[:, 0]
H = float(ncell)
ifaces = [(float(c), float(c)) for c in range(1, ncell)]       # (z_bottom, z_top) of each interface
for h in head:
    if len(h) > 3 and h[1] == "z_top": H = float(h[3])         # total height (plates included)
    if len(h) > 2 and h[1] == "interfaces":
        v = [float(w) for w in h[h.index("top):") + 1:]] if "top):" in h else []
        ifaces = list(zip(v[0::2], v[1::2]))
uniform = all(b == t for b, t in ifaces) and abs(H - ncell) < 1e-9
T = d[:, 2].reshape(nz, nx)
if (Tb, Tt) != (1.0, 0.0):                 # files from older versions: convert to 0..1
    T = (T - Tt) / (Tb - Tt); Tb, Tt = 1.0, 0.0
UZ = d[:, 3].reshape(nz, nx)
UX = d[:, 4].reshape(nz, nx) if d.shape[1] > 4 else None
if a.field in ("velocity", "speed") and UX is None:
    raise SystemExit("this slice file has no horizontal velocity (written by an older version); rerun to get it")
F = {"T": T, "uz": UZ, "velocity": UZ, "speed": None}[a.field]
if a.field == "speed": F = np.sqrt(UX ** 2 + UZ ** 2)

# ---- pad with boundary values so the picture reaches the walls
xp = np.concatenate(([-R], x, [R])); zp = np.concatenate(([0.0], z, [H]))
Fp = np.empty((nz + 2, nx + 2))
Fp[1:-1, 1:-1] = F
if a.field == "T":
    lin = side == "conducting" and uniform       # linear wall profile only for a uniform stack
    Fp[1:-1, 0] = (1.0 - z / H) if lin else F[:, 0]
    Fp[1:-1, -1] = (1.0 - z / H) if lin else F[:, -1]
    Fp[0, :], Fp[-1, :] = Tb, Tt
else:                                   # no-slip walls
    Fp[1:-1, 0] = Fp[1:-1, -1] = 0.0; Fp[0, :] = Fp[-1, :] = 0.0

aspect = (2 * R) / H
if aspect >= 1: npx, npz = a.px, max(50, int(a.px / aspect))
else:           npx, npz = max(50, int(a.px * aspect)), a.px
if aspect <= 1: fig_h = 9.0; fig_w = max(2.2, 9.0 * aspect) + 2.2
else:           fig_w = 12.0; fig_h = max(3.0, 9.8 / aspect) + 1.2
fig, ax = plt.subplots(figsize=(fig_w, fig_h))
if a.field == "T": vmin, vmax = 0.0, 1.0
elif a.field == "speed": vmin, vmax = 0.0, F.max()
else: vmin, vmax = -np.abs(F).max(), np.abs(F).max()
if a.raw:
    im = ax.pcolormesh(x, z, F, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
else:
    xf = np.linspace(-R, R, npx); zf = np.linspace(0, H, npz)
    Fx = PchipInterpolator(xp, Fp, axis=1)(xf)          # separable monotone cubic: x, then z
    Ff = PchipInterpolator(zp, Fx, axis=0)(zf)
    im = ax.imshow(Ff, origin="lower", extent=(-R, R, 0, H), cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="bilinear", aspect="equal")
    if a.field in ("velocity", "speed"):     # in-plane streamlines (projection of the 3D flow)
        def fine(G2):
            P2 = np.zeros((nz + 2, nx + 2)); P2[1:-1, 1:-1] = G2         # no-slip walls
            return PchipInterpolator(zp, PchipInterpolator(xp, P2, axis=1)(xf), axis=0)(zf)
        ux_f, uz_f = fine(UX), fine(UZ)
        sp = np.hypot(ux_f, uz_f)
        ax.streamplot(xf, zf, ux_f, uz_f, density=a.density * np.array([max(0.3, aspect), 1.0]),
                      color="k", linewidth=0.5 + 1.5 * sp / max(sp.max(), 1e-30), arrowsize=0.7)
    if a.contours > 0:
        ax.contour(xf, zf, Ff, levels=np.linspace(vmin, vmax, a.contours + 2)[1:-1],
                   colors="k", linewidths=0.4, alpha=0.6)
for zb, zt in ifaces:                       # interfaces: a line; plates: a shaded band
    if zt - zb > 1e-12: ax.axhspan(zb, zt, color="0.55", alpha=0.6, lw=0)
    else: ax.axhline(zb, color="k", lw=0.8)
ax.set_xlim(-R, R); ax.set_ylim(0, H); ax.set_aspect("equal")
ax.set_xlabel("x / H"); ax.set_ylabel("z / H")
name = {"T": "temperature", "uz": "vertical velocity", "velocity": "velocity: $u_z$ (colour) + in-plane streamlines",
        "speed": "in-plane speed + streamlines"}[a.field]
ax.set_title(f"{name}\n{plane}\nt = {t:.4g}" if aspect < 0.4 else f"{name}, {plane}, t = {t:.4g}", fontsize=9)
fig.colorbar(im, ax=ax, label={"T": "T  (1 = bottom plate, 0 = top plate)", "speed": "$|u|$ (free-fall units)"}.get(a.field, "$u_z$ (free-fall units)"),
             shrink=0.6)
fig.tight_layout(); fig.savefig(out, dpi=a.dpi)
print("wrote", out, f"({npx}x{npz} interpolated pixels, {a.dpi} dpi)" if not a.raw else "(raw cells)")
if SHOW:
    plt.show()
