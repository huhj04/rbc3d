#!/usr/bin/env python3
"""Draw the grid a simulation uses: the cell faces as lines, in a vertical section through the
axis (r-z) and in a horizontal section (top view, r-theta).

The grid is rebuilt from the parameters with the same formulas as src/grid.c, so it works
before a run starts (from the input file) as well as for a finished run (from its saved
parameters: the newest checkpoint's meta.txt, else log/run.log).

Usage (from rbc/):
  python3 scripts/plot_grid.py <input.in | run_dir> [options] [--show]
Examples:
  python3 scripts/plot_grid.py input/mycase.in                  # -> input/mycase_grid.png
  python3 scripts/plot_grid.py runs/Asp005_Ra1e9_n3             # -> runs/Asp005_Ra1e9_n3/grid.png
  python3 scripts/plot_grid.py runs/Asp005_Ra1e9_n3 --zoom 0.9 1.15   # only 0.9 <= z <= 1.15
  python3 scripts/plot_grid.py runs/Asp005_Ra1e9_n3 --cell 2    # only cell 2 (counted from the bottom)
Options:
  --zoom ZMIN ZMAX   draw only this height range of the side view (z in cell heights, 0 = hot plate)
  --cell C           draw only cell C (1 = bottom cell) of the side view
  --equal            true proportions in the side view (default: stretched to fit; a thin
                     column would otherwise be a sliver)
  --out FILE         output image (default: <run_dir>/grid.png or <input>_grid.png)
  --show             also open an interactive window (zoom in to see the clustering)

Lines: thin = cell faces; thick black = no-slip walls (plates and interfaces); grey bands =
solid plate rows (resolved plates are drawn with their rows, a lumped plate is one row).
The side view shows -R..R: the faces at r and -r are the same faces seen on both sides of the axis.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, glob, argparse, math
import numpy as np, matplotlib

DEFAULTS = dict(aspect_ratio=1.0, n_cells=1, Nt=32, Nr=16, refine=1, z_cluster=1.5, r_cluster=1.2,
                Nz_cell=[32], interface_model=["resolved"], interface_thickness=[0.0], interface_points=[8])


def read_params(path):
    """Grid parameters from an input file, a meta.txt or a run.log ('key = value' lines)."""
    p = dict(DEFAULTS)
    seen = set()
    with open(path, errors="replace") as f:
        for line in f:
            line = line.split("#")[0]
            if "=" not in line:
                continue
            k, v = (s.strip() for s in line.split("=", 1))
            if k not in DEFAULTS or k in seen or not v:
                continue
            seen.add(k)            # first occurrence: run.log repeats the list after every restart
            items = v.replace(",", " ").split()
            if k == "interface_model":
                p[k] = items
            elif k in ("Nz_cell", "interface_points"):
                p[k] = [int(float(x)) for x in items]
            elif k == "interface_thickness":
                p[k] = [float(x) for x in items]
            elif k in ("n_cells", "Nt", "Nr", "refine"):
                p[k] = int(float(items[0]))
            else:
                p[k] = float(items[0])
    return p


def find_params(arg):
    """The parameter file for an input file or a run directory."""
    if os.path.isfile(arg):
        return arg
    latest = os.path.join(arg, "checkpoints", "latest", "meta.txt")
    if os.path.exists(latest):
        return latest
    metas = sorted(glob.glob(os.path.join(arg, "checkpoints", "ckpt_*", "meta.txt")))
    if metas:
        return metas[-1]
    log = os.path.join(arg, "log", "run.log")
    if os.path.exists(log):
        return log
    sys.exit(f"{arg}: not an input file, and no checkpoints/*/meta.txt or log/run.log in it")


def expand(lst, n, name):
    if n <= 0:
        return []
    if len(lst) == 1:
        return lst * n
    if len(lst) == n:
        return lst
    sys.exit(f"{name} has {len(lst)} values; it needs 1 or {n}")


def cluster_map(xi, a):          # = grid.c cluster_map: clustered at both ends of a cell
    return xi if a < 1e-8 else 0.5 * (1.0 + np.tanh(a * (2.0 * xi - 1.0)) / math.tanh(a))


def side_map(xi, b):             # = grid.c side_map: clustered toward the sidewall
    return xi if b < 1e-8 else np.tanh(b * xi) / math.tanh(b)


def build_grid(p):
    """Faces and layout exactly as grid_build (src/grid.c)."""
    n, ref = p["n_cells"], p["refine"]
    nzc = expand(p["Nz_cell"], n, "Nz_cell")
    model = expand(p["interface_model"], n - 1, "interface_model")
    thick = expand(p["interface_thickness"], n - 1, "interface_thickness")
    pts = expand(p["interface_points"], n - 1, "interface_points")
    Nt, Nr, R = p["Nt"] * ref, p["Nr"] * ref, 0.5 * p["aspect_ratio"]
    rf = R * side_map(np.arange(Nr + 1) / Nr, p["r_cluster"])
    rf[0], rf[-1] = 0.0, R
    zf, walls, cells, plates = [0.0], [], [], []
    z0 = 0.0
    for c in range(n):
        m = nzc[c] * ref
        zc_ = z0 + cluster_map(np.arange(1, m + 1) / m, p["z_cluster"])
        cells.append((z0, z0 + 1.0, m))
        walls += [z0, z0 + 1.0]
        zf += list(zc_)
        z0 += 1.0
        if c < n - 1:
            lumped, e = model[c] == "lumped", thick[c]
            nzs = 1 if lumped else (pts[c] * ref if e > 0 else 0)
            if nzs:
                zf += [z0 + e * k / nzs for k in range(1, nzs + 1)]
                plates.append((z0, z0 + e, nzs, "lumped" if lumped else "resolved"))
                walls.append(z0 + e)
            z0 += e
    zf = np.array(zf)
    zf[-1] = z0
    return dict(Nt=Nt, Nr=Nr, Nz=len(zf) - 1, R=R, rf=rf, zf=zf, th=np.arange(Nt) * 2 * np.pi / Nt,
                walls=sorted(set(walls)), cells=cells, plates=plates, Ztop=z0)


def main():
    ap = argparse.ArgumentParser(description="Draw the solver's grid",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("source", help="input file (.in) or run directory")
    ap.add_argument("--zoom", type=float, nargs=2, metavar=("ZMIN", "ZMAX"))
    ap.add_argument("--cell", type=int)
    ap.add_argument("--equal", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    show = a.show
    if show and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("--show: no display available here; writing the PNG only")
        show = False
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    pfile = find_params(a.source)
    p = read_params(pfile)
    g = build_grid(p)
    R, rf, zf = g["R"], g["rf"], g["zf"]

    # ---- summary ---------------------------------------------------------------------------
    dz, dr = np.diff(zf), np.diff(rf)
    print(f"parameters from {pfile}")
    print(f"aspect ratio (one cell) = {p['aspect_ratio']:g}, R = {R:g}, n_cells = {p['n_cells']}, "
          f"total height = {g['Ztop']:g}")
    print(f"grid: Nt = {g['Nt']}, Nr = {g['Nr']}, Nz = {g['Nz']}  ({g['Nt'] * g['Nr'] * g['Nz']:,} points)")
    print(f"r spacing: {dr.min():.3g} (at the wall) .. {dr.max():.3g} (at the axis); "
          f"theta spacing at the wall R dtheta = {R * 2 * np.pi / g['Nt']:.3g}")
    fl = np.ones(len(dz), bool)
    for (z0, z1, nzs, _) in g["plates"]:
        fl &= ~((zf[:-1] >= z0 - 1e-12) & (zf[1:] <= z1 + 1e-12))
    print(f"z spacing in the fluid: {dz[fl].min():.3g} (at plates/interfaces) .. {dz[fl].max():.3g} (mid-cell)")
    for i, (z0, z1, nzs, kind) in enumerate(g["plates"]):
        print(f"plate {i + 1}: {kind}, z = {z0:g} .. {z1:g}, {nzs} row(s)")

    # ---- height range of the side view -------------------------------------------------------
    zlo, zhi = 0.0, g["Ztop"]
    if a.cell:
        if not 1 <= a.cell <= len(g["cells"]):
            sys.exit(f"--cell must be 1..{len(g['cells'])}")
        z0, z1, _ = g["cells"][a.cell - 1]
        pad = 0.02 * (z1 - z0)
        zlo, zhi = z0 - pad, z1 + pad
    if a.zoom:
        zlo, zhi = a.zoom
    span = zhi - zlo

    # ---- figure ----------------------------------------------------------------------------
    if a.equal:
        side_w = max(2.0, min(10.0, 9.0 * 2 * R / span))
        fig = plt.figure(figsize=(side_w + 6.5, 9))
        gs = fig.add_gridspec(1, 2, width_ratios=[side_w, 6])
    else:
        fig = plt.figure(figsize=(12, 9))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.2])
    ax, at = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # side view: faces at -R..R and at z
    zin = zf[(zf >= zlo - 1e-12) & (zf <= zhi + 1e-12)]
    xs = np.concatenate([-rf[::-1], rf[1:]])
    lw = 0.5 if len(zin) < 300 else 0.25
    for (z0, z1, nzs, kind) in g["plates"]:
        ax.fill_between([-R, R], z0, z1, color="0.75", lw=0, zorder=0)
    ax.add_collection(LineCollection([[(-R, z), (R, z)] for z in zin], colors="tab:blue", linewidths=lw))
    ax.add_collection(LineCollection([[(x, max(zlo, 0)), (x, min(zhi, g["Ztop"]))] for x in xs],
                                     colors="tab:blue", linewidths=lw))
    ax.add_collection(LineCollection([[(-R, z), (R, z)] for z in g["walls"] if zlo <= z <= zhi],
                                     colors="black", linewidths=1.4))
    ax.plot([-R, -R], [max(zlo, 0), min(zhi, g["Ztop"])], "k", lw=1.4)
    ax.plot([R, R], [max(zlo, 0), min(zhi, g["Ztop"])], "k", lw=1.4)
    ax.axvline(0, color="0.4", lw=0.6, ls=":")
    ax.set_xlim(-1.05 * R, 1.05 * R)
    ax.set_ylim(zlo, zhi)
    if a.equal:
        ax.set_aspect("equal")
        ax.tick_params(axis="x", labelrotation=90)
    ax.set_xticks([-R, 0, R])
    ax.set_xticklabels([f"{-R:.3g}", "0", f"{R:.3g}"])
    ax.set_xlabel("x  (axis 0, wall ±R)")
    ax.set_ylabel("z  (cell heights; 0 = hot plate)")
    ax.set_title(f"side view\n{max(len(zin) - 1, 0)} of Nz = {g['Nz']} rows", fontsize=9)

    # top view: circles at the r faces, rays at the theta faces
    tt = np.linspace(0, 2 * np.pi, 361)
    at.add_collection(LineCollection([np.column_stack([r * np.cos(tt), r * np.sin(tt)]) for r in rf[1:]],
                                     colors="tab:blue", linewidths=0.5))
    at.add_collection(LineCollection([[(0, 0), (R * np.cos(t), R * np.sin(t))] for t in g["th"]],
                                     colors="tab:blue", linewidths=0.5))
    at.plot(R * np.cos(tt), R * np.sin(tt), "k", lw=1.4)
    at.set_xlim(-1.05 * R, 1.05 * R); at.set_ylim(-1.05 * R, 1.05 * R)
    at.set_aspect("equal")
    at.set_xlabel("x"); at.set_ylabel("y")
    at.set_title(f"top view: Nr = {g['Nr']} rings, Nt = {g['Nt']} sectors", fontsize=9)

    src = os.path.basename(os.path.normpath(a.source))
    fig.suptitle(f"{src}: grid {g['Nt']} x {g['Nr']} x {g['Nz']} (Nt x Nr x Nz), "
                 f"{p['n_cells']} cell(s), cell aspect ratio {p['aspect_ratio']:g}", fontsize=11)
    fig.tight_layout()
    if a.out:
        out = a.out
    elif os.path.isdir(a.source):
        out = os.path.join(a.source, "grid.png")
    else:
        out = os.path.splitext(a.source)[0] + "_grid.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)
    if show:
        plt.show()


if __name__ == "__main__":
    main()
