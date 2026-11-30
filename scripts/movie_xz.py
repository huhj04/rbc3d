#!/usr/bin/env python3
"""Movie of the xz slices (vertical plane through the cylinder axis, or the whole 2D field of an
rbc2d run) of a run.

Every slices/xz_t*.dat file of the run becomes one frame, in time order, with a
colour scale that is FIXED for the whole movie (temperature 0..1; velocities
symmetric around 0 with the largest |value| over all frames), so frames compare.

Output: MP4 if ffmpeg is available (module load ffmpeg, if your cluster has it),
otherwise an animated GIF (needs only matplotlib/Pillow). Choose with the file
extension of --out; .mp4 falls back to .gif automatically when ffmpeg is missing.

Usage (from rbc/):
  python3 scripts/movie_xz.py runs/myrun                       # temperature -> runs/myrun/movie_T.mp4/.gif
  python3 scripts/movie_xz.py runs/myrun --field uz             # vertical velocity
  python3 scripts/movie_xz.py runs/myrun --field velocity       # u_z + in-plane streamlines (slower)
  options: --out FILE  --fps 10  --t-start 50  --t-end 300  --every 2  --px 700  --dpi 120  --cmap NAME
           --contours 9 (isotherms)  --vmax 0.3 (fixed colour range for velocities)
           --max-frames 2000 (0 = no limit)
Frames come from xz_interval in the input file: e.g. xz_interval = 0.5 gives one frame
per 0.5 free-fall times. xz_final.dat is not used (it repeats the last time).

Long runs: slices are read one at a time (memory stays small), and if more than --max-frames
slices are selected, every N-th is used automatically (the script prints N).  GIFs hold all
frames in memory, so they are limited to 600 frames; install ffmpeg for longer movies.
"""
import os
# Login nodes limit the threads per user; numpy's OpenBLAS would otherwise start one thread per
# core (64+) and fail with "pthread_create failed ... Resource temporarily unavailable".
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, glob, shutil, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from scipy.interpolate import PchipInterpolator

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--field", default="T", choices=["T", "uz", "speed", "velocity"])
ap.add_argument("--out", default=None)
ap.add_argument("--fps", type=float, default=10)
ap.add_argument("--t-start", type=float, default=-1e300)
ap.add_argument("--t-end", type=float, default=1e300)
ap.add_argument("--every", type=int, default=1, help="use every N-th slice")
ap.add_argument("--px", type=int, default=700, help="interpolated pixels along the longer side")
ap.add_argument("--dpi", type=int, default=120)
ap.add_argument("--cmap", default=None)
ap.add_argument("--contours", type=int, default=0)
ap.add_argument("--vmax", type=float, default=None, help="colour range for velocities (default: from sampled frames)")
ap.add_argument("--max-frames", type=int, default=2000, help="use every N-th slice above this many (0 = no limit)")
a = ap.parse_args()
GIF_MAX = 600


def load(fn):
    head = [l.split() for l in open(fn) if l.startswith("#")]
    t = float(head[0][head[0].index("=") + 1])
    nx, nz, R, ncell = int(head[1][3]), int(head[1][6]), float(head[1][9]), int(head[1][12])
    side, Tb, Tt = "insulating", 0.5 * ncell, -0.5 * ncell
    if len(head) > 3 and head[2][1] == "sidewall":
        side, Tb, Tt = head[2][3], float(head[2][6]), float(head[2][9])
    d = np.loadtxt(fn)
    x = d[:, 0].reshape(nz, nx)[0]; z = d[:, 1].reshape(nz, nx)[:, 0]
    T = d[:, 2].reshape(nz, nx)
    if (Tb, Tt) != (1.0, 0.0):
        T = (T - Tt) / (Tb - Tt)
    UZ = d[:, 3].reshape(nz, nx)
    UX = d[:, 4].reshape(nz, nx) if d.shape[1] > 4 else np.zeros_like(UZ)
    H = float(ncell); ifaces = [(float(c), float(c)) for c in range(1, ncell)]
    for h in head:
        if len(h) > 3 and h[1] == "z_top": H = float(h[3])
        if len(h) > 2 and h[1] == "interfaces" and "top):" in h:
            v = [float(w) for w in h[h.index("top):") + 1:]]; ifaces = list(zip(v[0::2], v[1::2]))
    return dict(t=t, x=x, z=z, R=R, H=H, ncell=ncell, side=side, T=T, UZ=UZ, UX=UX, ifaces=ifaces,
                uniform=all(b == t_ for b, t_ in ifaces) and abs(H - ncell) < 1e-9)


def slice_time(fn):
    """time from the file name xz_t<time>.dat (no need to open it); header as a fallback"""
    try:
        return float(os.path.basename(fn)[4:-4])
    except ValueError:
        for line in open(fn):
            if line.startswith("#") and "t =" in line:
                return float(line.split("t =")[1].split()[0])
        return None


out = a.out or os.path.join(a.run_dir, f"movie_{a.field}.mp4")
if not (out.endswith(".mp4") or out.endswith(".gif")):
    sys.exit("--out must end in .mp4 or .gif")
if out.endswith(".mp4") and not (animation.writers.is_available("ffmpeg") and shutil.which("ffmpeg")):
    out = out[:-4] + ".gif"
    print("ffmpeg not found (Discovery: module load ffmpeg; Mac: brew install ffmpeg) -> writing an animated GIF instead")

TF = []
for f in glob.glob(os.path.join(a.run_dir, "slices", "xz_t*.dat")):
    t = slice_time(f)
    if t is not None and a.t_start <= t <= a.t_end:
        TF.append((t, f))
TF.sort()
TF = TF[::max(1, a.every)]


def thin(lst, limit, why):
    if limit and len(lst) > limit:
        n = -(-len(lst) // limit)                    # ceil
        print(f"{len(lst)} slices selected; {why}: using every {n}-th ({-(-len(lst) // n)} frames). "
              f"Use --t-start/--t-end for a shorter stretch, or --max-frames to change the limit.")
        return lst[::n]
    return lst


TF = thin(TF, a.max_frames, f"more than --max-frames {a.max_frames}")
if out.endswith(".gif"):
    TF = thin(TF, GIF_MAX, f"a GIF keeps every frame in memory (limit {GIF_MAX})")
if len(TF) < 2:
    sys.exit(f"need at least 2 slices in {a.run_dir}/slices (found {len(TF)}); set a smaller xz_interval")


_cache = {}
def get(i):
    """load slice i on demand (only the most recent one is kept)"""
    if i not in _cache:
        _cache.clear()
        try:
            _cache[i] = load(TF[i][1])
        except Exception as e:                       # e.g. a slice being written right now
            print(f"skipping {os.path.basename(TF[i][1])}: {e}", file=sys.stderr)
            _cache[i] = load(TF[0][1]) if i else None
    return _cache[i]


s0 = get(0)
R, H, ncell = s0["R"], s0["H"], s0["ncell"]
x, z = s0["x"], s0["z"]
xp = np.concatenate(([-R], x, [R])); zp = np.concatenate(([0.0], z, [H]))
aspect = 2 * R / H
if aspect >= 1: npx, npz = a.px, max(50, int(a.px / aspect))
else:           npx, npz = max(50, int(a.px * aspect)), a.px
xf = np.linspace(-R, R, npx); zf = np.linspace(0, H, npz)


def field(s):
    if a.field == "T": return s["T"]
    if a.field == "speed": return np.hypot(s["UX"], s["UZ"])
    return s["UZ"]


def fine(s, F, scalar_T):
    Fp = np.zeros((len(z) + 2, len(x) + 2)); Fp[1:-1, 1:-1] = F
    if scalar_T:
        wall = (1.0 - z / H) if (s["side"] == "conducting" and s["uniform"]) else None
        Fp[1:-1, 0] = wall if wall is not None else F[:, 0]
        Fp[1:-1, -1] = wall if wall is not None else F[:, -1]
        Fp[0, :], Fp[-1, :] = 1.0, 0.0
    return PchipInterpolator(zp, PchipInterpolator(xp, Fp, axis=1)(xf), axis=0)(zf)


if a.field == "T":
    vmin, vmax = 0.0, 1.0
else:                         # fixed scale from up to 60 frames spread over the movie (or --vmax)
    if a.vmax is not None:
        m = a.vmax
    else:
        idx = sorted(set(np.linspace(0, len(TF) - 1, min(60, len(TF))).astype(int)))
        m = max((np.abs(field(get(i))).max() for i in idx), default=1.0)
        print(f"colour range +/- {m:.3g} (largest |value| in {len(idx)} sampled frames; fix it with --vmax)")
    vmin, vmax = (0.0, m) if a.field == "speed" else (-m, m)
cmap = a.cmap or ("viridis" if a.field == "speed" else "RdBu_r")

if aspect <= 1: fig_h = 7.0; fig_w = max(2.4, 7.0 * aspect) + 2.2
else:           fig_w = 10.0; fig_h = max(3.0, 8.0 / aspect) + 1.2
fig, ax = plt.subplots(figsize=(fig_w, fig_h))
im = ax.imshow(fine(s0, field(s0), a.field == "T"), origin="lower", extent=(-R, R, 0, H), cmap=cmap,
               vmin=vmin, vmax=vmax, interpolation="bilinear", aspect="equal")
for zb, zt in s0["ifaces"]:
    if zt - zb > 1e-12: ax.axhspan(zb, zt, color="0.55", alpha=0.6, lw=0)
    else: ax.axhline(zb, color="k", lw=0.8)
ax.set_xlim(-R, R); ax.set_ylim(0, H); ax.set_xlabel("x / H"); ax.set_ylabel("z / H")
label = {"T": "T  (1 = bottom, 0 = top)", "speed": "$|u|$ in plane (free-fall units)"}.get(a.field, "$u_z$ (free-fall units)")
fig.colorbar(im, ax=ax, label=label, shrink=0.6)
PLANE = "2D slot" if "2D" in open(TF[0][1]).readline() else "plane through the axis"
title = ax.set_title(f"temperature, {PLANE}\nt = 0", fontsize=9)   # 2 lines: reserve space
extra = []                                    # streamlines / contours, redrawn every frame


def draw(i):
    s = get(i)
    for e in extra:
        try: e.remove()
        except Exception: pass
    extra.clear()
    F = fine(s, field(s), a.field == "T")
    im.set_data(F)
    if a.field == "velocity":
        ux_f, uz_f = fine(s, s["UX"], False), fine(s, s["UZ"], False)
        sp = np.hypot(ux_f, uz_f)
        before = set(ax.get_children())
        ax.streamplot(xf, zf, ux_f, uz_f, density=1.0 * np.array([max(0.3, aspect), 1.0]), color="k",
                           linewidth=0.4 + 1.2 * sp / max(sp.max(), 1e-30), arrowsize=0.6)
        extra.extend(set(ax.get_children()) - before)     # lines and every arrow patch
    if a.contours > 0:
        cs = ax.contour(xf, zf, F, levels=np.linspace(vmin, vmax, a.contours + 2)[1:-1], colors="k",
                        linewidths=0.4, alpha=0.6)
        extra.append(cs)
    name = {"T": "temperature", "uz": "vertical velocity", "speed": "in-plane speed",
            "velocity": "$u_z$ + streamlines"}[a.field]
    title.set_text(f"{name}, {PLANE}\nt = {s['t']:.2f}")
    if i % 100 == 0 or i == len(TF) - 1:
        print(f"frame {i + 1}/{len(TF)}  (t = {s['t']:.3f})", flush=True)
    return [im, title]


fig.tight_layout()
anim = animation.FuncAnimation(fig, draw, frames=len(TF), init_func=lambda: [im, title], blit=False, cache_frame_data=False)
if out.endswith(".mp4"):
    # -threads 2: the H.264 encoder otherwise starts one thread per core, which fails on login nodes
    # (thread limit per user: "Error while opening encoder"); the pad filter makes width and height
    # even, which H.264/yuv420p requires.  Frames are streamed to ffmpeg: memory stays small.
    ff = animation.FFMpegWriter(fps=a.fps, bitrate=4000,
                                extra_args=["-threads", "2", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
    try:
        anim.save(out, writer=ff, dpi=a.dpi)
    except Exception as e:
        print(f"ffmpeg could not write the MP4 ({type(e).__name__}); writing an animated GIF instead")
        try: os.remove(out)
        except OSError: pass
        out = out[:-4] + ".gif"
        TF = thin(TF, GIF_MAX, f"a GIF keeps every frame in memory (limit {GIF_MAX})")
        _cache.clear()
        anim = animation.FuncAnimation(fig, draw, frames=len(TF), init_func=lambda: [im, title], blit=False,
                                       cache_frame_data=False)
if out.endswith(".gif"):
    anim.save(out, writer=animation.PillowWriter(fps=a.fps), dpi=a.dpi)
print(f"wrote {out}: {len(TF)} frames, t = {TF[0][0]:.4g} .. {TF[-1][0]:.4g}, {a.fps:g} frames/s")
