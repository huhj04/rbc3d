#!/usr/bin/env python3
"""Recommended grid (Nt, Nr, Nz_cell, z_cluster) for given Ra, Pr, aspect ratio -- before a run.

Criteria (per cell; Ra and Gamma are the per-cell values of the input file):
  Nu      ~ 0.124 Ra^0.309  (wide-cell value: an upper bound for thin cells -> safe)
  lambda  = H / (2 Nu)                              thermal boundary layer
  lam_u   = lambda * sqrt(Pr)  if Pr < 1            viscous boundary layer (thinner for Pr < 1)
  eta     = pi (Pr^2 / (Ra Nu))^(1/4) H             Kolmogorov scale (Groetzbach 1983)
            / sqrt(Pr) if Pr > 1                     Batchelor scale
  N_BL    = max(6, 0.35 Ra^0.15) points inside the thinner boundary layer (Shishkina et al. 2010)
  z: N_BL points in the plate boundary layer and dz <= eta in the bulk
  r: N_BL points in the sidewall boundary layer and dr <= eta;   Nr >= 16 (r_cluster 1.2-2.0)
  theta: arc 2 pi R / Nt <= eta at the wall;  Nt >= 32, even, FFT-friendly (2^a 3^b 5^c)
The recommendation adds ~20 % margin in z. After the run starts convecting, check with
  python3 scripts/adapt_grid.py run.in --dry-run
which repeats the test with the run's real Nu.

Usage:
  python3 scripts/suggest_grid.py --ra 1e9 --pr 0.7 --gamma 0.05 [--ncells 1]
  python3 scripts/suggest_grid.py --table [--pr 0.7]          # table over Gamma and Ra
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, math
# Plain Python only (no numpy), so this also runs with the system python3 of a login node.


def cluster(xi, al):  # same maps as grid.c
    return xi if al < 1e-8 else 0.5 * (1 + math.tanh(al * (2 * xi - 1)) / math.tanh(al))


def side(xi, b):
    return xi if b < 1e-8 else math.tanh(b * xi) / math.tanh(b)


FFT = sorted({2 ** a * 3 ** b * 5 ** c for a in range(1, 13) for b in range(3) for c in range(3)})


def suggest(Ra, Pr, G, margin=1.2):
    R = 0.5 * G
    Nu = max(1.5, 0.124 * Ra ** 0.309)
    lam = 1.0 / (2 * Nu)
    lam_b = lam * math.sqrt(Pr) if Pr < 1 else lam
    eta = math.pi * (Pr * Pr / (Ra * Nu)) ** 0.25
    if Pr > 1:
        eta /= math.sqrt(Pr)
    nbl = max(6.0, 0.35 * Ra ** 0.15)
    best = None
    for zc in (1.5, 2.0, 2.5):
        for nz in range(32, 8193, 16):
            zf = [cluster(i / nz, zc) for i in range(nz + 1)]          # cell faces, 0 to 1
            in_bl = sum(1 for i in range(nz) if 0.5 * (zf[i] + zf[i + 1]) < lam_b)
            if in_bl >= nbl and max(zf[i + 1] - zf[i] for i in range(nz)) <= eta:
                break
        if best is None or nz < best[0] * 0.95:      # prefer the milder clustering unless clearly cheaper
            best = (nz, zc)
    nz_min, zc = best
    nz = int(math.ceil(nz_min * margin / 16) * 16)
    bestr = None
    for rc in (1.2, 1.5, 2.0):                        # stronger sidewall clustering for wide cells
        for nr in range(16, 4097, 8):
            rf = [R * side(i / nr, rc) for i in range(nr + 1)]          # radial faces, 0 to R
            in_bl = sum(1 for i in range(nr) if 0.5 * (rf[i] + rf[i + 1]) > R - lam_b)
            if max(rf[i + 1] - rf[i] for i in range(nr)) <= eta and in_bl >= nbl:
                break
        if bestr is None or nr < bestr[0] * 0.9:
            bestr = (nr, rc)
    nr, rc = bestr
    nt = next(n for n in FFT if n >= max(32, 2 * math.pi * R / eta))
    return dict(Nt=nt, Nr=nr, rc=rc, Nz=nz, Nz_min=nz_min, zc=zc, Nu=Nu, eta=eta, lam=lam_b, nbl=nbl)


ap = argparse.ArgumentParser()
ap.add_argument("--ra", type=float); ap.add_argument("--pr", type=float, default=0.7)
ap.add_argument("--gamma", type=float); ap.add_argument("--ncells", type=int, default=1)
ap.add_argument("--table", action="store_true")
a = ap.parse_args()

if a.table:
    gammas = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
    ras = (1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11)
    print(f"Recommended Nt x Nr x Nz_cell  (Pr = {a.pr:g}; z_cluster 1.5 unless marked z2.0/z2.5; r_cluster 1.2 unless marked r1.5/r2.0)")
    print("Ra \\ Gamma " + "".join(f"{g:>24g}" for g in gammas))
    for Ra in ras:
        row = f"{Ra:<11.0e}"
        for G in gammas:
            s = suggest(Ra, a.pr, G)
            mark = ("" if s["zc"] == 1.5 else f" z{s['zc']:g}") + ("" if s["rc"] == 1.2 else f" r{s['rc']:g}")
            row += f"{s['Nt']}x{s['Nr']}x{s['Nz']}{mark}".rjust(24)
        print(row)
    print("Valid only above onset; per cell; thin cells near onset have a lower Nu and need less.")
else:
    if a.ra is None or a.gamma is None:
        ap.error("give --ra and --gamma (per-cell values), or --table")
    s = suggest(a.ra, a.pr, a.gamma)
    pts = s["Nt"] * s["Nr"] * s["Nz"] * a.ncells
    print(f"Ra = {a.ra:g}, Pr = {a.pr:g}, Gamma = {a.gamma:g} (per cell), {a.ncells} cell(s)")
    print(f"  estimates: Nu ~ {s['Nu']:.3g} (wide-cell value), boundary layer {s['lam']:.3g} H, "
          f"eta {s['eta']:.3g} H, need >= {s['nbl']:.1f} points in each boundary layer")
    print(f"  recommended:  Nt = {s['Nt']}   Nr = {s['Nr']}   Nz_cell = {s['Nz']}   z_cluster = {s['zc']:g}   r_cluster = {s['rc']:g}")
    print(f"  (minimum that passes: Nz_cell = {s['Nz_min']});  total {pts / 1e6:.2f} M points;  "
          f"MPI ranks <= {s['Nt'] // 2}")
