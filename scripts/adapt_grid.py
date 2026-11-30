#!/usr/bin/env python3
"""Restart-time adaptive grid refinement (the practical AMR step for this solver).

Reads a run's input file and its Nusselt-number time series, estimates the boundary-
layer thickness lambda = H/(2 Nu) and the Kolmogorov/Batchelor scale
eta = pi (Pr^2/(Ra Nu))^(1/4) (Groetzbach 1983; / sqrt(Pr) for Pr > 1), and checks
  * points inside the thermal boundary layer at the plates   (>= --bl, default 8)
  * points inside lambda at the sidewall                     (>= --bl-side, default 5)
  * largest vertical / radial / azimuthal spacing in the bulk (<= --eta-factor * eta)
If the grid is too coarse it writes <input>_adapted.in with a larger grid (Nt, Nr,
Nz_cell; clustering kept), a new run_dir holding a copy of the latest checkpoint, and
restart = auto. Running the solver on that file interpolates the old solution onto the
new grid (regrid.c) and continues.  The same check can be repeated after the new run.

Stacks with per-cell Nz_cell lists: the check uses the largest list value and the reference
fluid's Ra and Pr (cells with another fluid: check them separately with suggest_grid.py).

Usage: python3 scripts/adapt_grid.py run.in [--bl 8] [--bl-side 5] [--eta-factor 2]
                                     [--t-avg 0.2] [--dry-run]
"""
import os
# Login nodes limit the threads per user; numpy's OpenBLAS would otherwise start one thread per
# core (64+) and fail with "pthread_create failed ... Resource temporarily unavailable".
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, math, os, shutil, sys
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


ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("--bl", type=int, default=8, help="points required inside the plate boundary layer")
ap.add_argument("--bl-side", type=int, default=5, help="points required inside lambda at the sidewall")
ap.add_argument("--eta-factor", type=float, default=2.0, help="max spacing / Kolmogorov scale in the bulk")
ap.add_argument("--t-avg", type=float, default=0.2, help="average Nu over the last fraction of the run")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

lines = open(a.input).read().splitlines()
P = {}
for l in lines:
    s = l.split("#")[0]
    if "=" in s:
        k, v = s.split("=", 1); P[k.strip()] = v.strip()
g = lambda k, d: float(P.get(k, d))
Ra, Pr, G = g("Ra", 1e5), g("Pr", 1), g("aspect_ratio", 1)
nz_list = [int(float(v)) for v in P.get("Nz_cell", "32").replace(",", " ").split()]   # one value or one per cell
Nt, Nr, Nzc, ref = int(g("Nt", 32)), int(g("Nr", 16)), max(nz_list), int(g("refine", 1))
zc, rcl = g("z_cluster", 1.5), g("r_cluster", 1.2)
run_dir = P.get("run_dir", "run")

ts = os.path.join(run_dir, "timeseries", "nusselt.dat")
if not os.path.exists(ts):
    sys.exit(f"no time series at {ts}: run the case first")
d = load_series(ts)
m = d[:, 0] >= d[-1, 0] - a.t_avg * (d[-1, 0] - d[0, 0])
Nu = max(1.0, 0.5 * (d[m, 1].mean() + d[m, 2].mean()))

def cluster(xi, al):          # same maps as grid.c
    return xi if al < 1e-8 else 0.5 * (1 + np.tanh(al * (2 * xi - 1)) / math.tanh(al))
def side(xi, b):
    return xi if b < 1e-8 else np.tanh(b * xi) / math.tanh(b)

lam = 1.0 / (2 * Nu)
eta = math.pi * (Pr * Pr / (Ra * Nu)) ** 0.25
if Pr > 1: eta /= math.sqrt(Pr)
R = 0.5 * G

def check(nt, nr, nz):
    zf = cluster(np.linspace(0, 1, nz + 1), zc)
    rf = R * side(np.linspace(0, 1, nr + 1), rcl)
    zcen = 0.5 * (zf[1:] + zf[:-1]); rcen = 0.5 * (rf[1:] + rf[:-1])
    n_bl = int((zcen < lam).sum())
    n_side = int((rcen > R - lam * min(1.0, G)).sum())
    dz_max = np.diff(zf).max(); dr_max = np.diff(rf).max(); arc = 2 * math.pi * R / nt
    ok = (n_bl >= a.bl and n_side >= a.bl_side and dz_max <= a.eta_factor * eta
          and dr_max <= a.eta_factor * eta and arc <= a.eta_factor * eta)
    return ok, n_bl, n_side, dz_max, dr_max, arc

nt, nr, nz = Nt * ref, Nr * ref, Nzc * ref
ok0, *s0 = check(nt, nr, nz)
print(f"Nu = {Nu:.4g}  ->  boundary layer lambda = {lam:.4g} H,  eta = {eta:.4g} H")
print(f"current grid {nt} x {nr} x {nz}: BL points {s0[0]}, sidewall points {s0[1]}, "
      f"max dz {s0[2]:.3g}, max dr {s0[3]:.3g}, arc at wall {s0[4]:.3g}  ->  {'OK' if ok0 else 'too coarse'}")
if ok0:
    sys.exit(0)
for it in range(60):              # grow each direction that fails, ~12 % per pass
    ok, nbl, nside, dz, dr, arc = check(nt, nr, nz)
    if ok: break
    if nbl < a.bl or dz > a.eta_factor * eta: nz = int(math.ceil(nz * 1.12 / 4) * 4)
    if nside < a.bl_side or dr > a.eta_factor * eta: nr = int(math.ceil(nr * 1.12 / 2) * 2)
    if arc > a.eta_factor * eta: nt = int(math.ceil(nt * 1.12 / 8) * 8)
ok, *s1 = check(nt, nr, nz)
print(f"adapted grid {nt} x {nr} x {nz}: BL points {s1[0]}, sidewall points {s1[1]}, "
      f"max dz {s1[2]:.3g}, max dr {s1[3]:.3g}, arc at wall {s1[4]:.3g}  ->  {'OK' if ok else 'still coarse (raise limits)'}")
if a.dry_run:
    sys.exit(0)

new_dir = run_dir.rstrip("/") + "_adapted"
out = a.input.rsplit(".", 1)[0] + "_adapted.in"
fz = nz / (Nzc * ref)                      # per-cell lists keep their proportions
nz_new = nz if len(nz_list) == 1 else ", ".join(str(int(math.ceil(v * ref * fz / 4) * 4)) for v in nz_list)
rep = {"Nt": nt, "Nr": nr, "Nz_cell": nz_new, "refine": 1, "run_dir": new_dir, "restart": "auto"}
new, seen = [], set()
for l in lines:
    k = l.split("#")[0].split("=")[0].strip()
    if k in rep: new.append(f"{k} = {rep[k]}"); seen.add(k)
    else: new.append(l)
for k, v in rep.items():
    if k not in seen: new.append(f"{k} = {v}")
open(out, "w").write("\n".join(new) + "\n")
ck = os.path.join(run_dir, "checkpoints", "latest")
if os.path.exists(ck):
    dst = os.path.join(new_dir, "checkpoints")
    os.makedirs(dst, exist_ok=True)
    real = os.path.realpath(ck); name = os.path.basename(real)
    shutil.copytree(real, os.path.join(dst, name), dirs_exist_ok=True)
    lk = os.path.join(dst, "latest")
    if os.path.lexists(lk): os.remove(lk)
    os.symlink(name, lk)
    print(f"wrote {out}; copied checkpoint {name} to {dst}.  Run:  ./rbc {out}")
else:
    print(f"wrote {out} (no checkpoint found: the adapted run starts fresh)")
