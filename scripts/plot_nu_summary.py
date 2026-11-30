#!/usr/bin/env python3
"""Final Nusselt number of every run in a runs/ directory, plotted against the number of cells,
the Rayleigh number or the aspect ratio, and written to a CSV table.

Run directories must be named   Asp<aspect>_Ra<Ra>[_<wall>]_n<cells>[-<trial>]
  <aspect>  the aspect ratio of the WHOLE container (diameter / total height), without its
            decimal point; the first digit is the integer part: 005 = 0.05, 05 = 0.5, 1 = 1,
            15 = 1.5  (= the per-cell aspect_ratio in the input file / n)
  <Ra>      the TOTAL Rayleigh number of the whole stack, in scientific notation whose mantissa
            drops its decimal point, like the aspect ratio: the first digit is the integer part:
            1e9 = 1e9, 95e8 = 9.5e8, 25e8 = 2.5e8, 125e7 = 1.25e7
            (a written point also works: 9.5e8)
            (= the per-cell Ra in the input file x n^4)
  <wall>    sidewall: c = conducting, i = insulating; no "_<wall>" means conducting
  <cells>   number of cells in the stack
  <trial>   trial number; no "-<trial>" means trial 1
e.g. Asp005_Ra1e9_c_n3 (conducting, trial 1), Asp005_Ra5e8_i_n1 (insulating), Asp005_Ra1e9_c_n9-9
(trial 9), Asp005_Ra1e9_n3 (old style, conducting).  Other directories are skipped.

"Final" Nu = the time average over the last 20 % of each run's simulated time (--avg-frac),
with a batch-means standard error as the error bar; --last uses the last line instead.

Three kinds of figure are written (NAME = nu_summary in the folder that HOLDS runs_dir, e.g.
rbc3d/nu_summary, by default -- never inside runs/):
  NAME_<panel>.png         every run as a small dot (colour = the third parameter)
  NAME_<panel>_mean.png    the average of the trials of each case, with its standard error
  NAME_<panel>_states.png  the trials of each case sorted into separate flow states (see below),
                           each state followed across the x axis in its own colour
Each panel value gets its own figure, e.g. NAME_n1.png, NAME_n2.png ... for --panel n (the
states figure also names the colour value and sidewall: NAME_n1_asp0.05_i_states.png).  When
there is only one panel (for example with --n 1) the files are simply NAME.png, NAME_mean.png
and NAME_states.png.  --combined puts all panels of a kind into one figure instead.
All are scatter plots of circles, without connecting lines.

Usage (from rbc/):
  python3 scripts/plot_nu_summary.py [runs_dir] [options] [--show]
  (runs_dir default: /scratch1/$USER/rbc3d/runs if that folder exists, else runs; RBC_RUNS overrides)
Examples:
  python3 scripts/plot_nu_summary.py runs                      # Nu vs n, a panel per aspect ratio, colour = Ra
  python3 scripts/plot_nu_summary.py runs --x Ra               # Nu vs Ra (log-log), panel = aspect, colour = n
  python3 scripts/plot_nu_summary.py runs --x asp --panel Ra   # Nu vs aspect ratio, a panel per Ra, colour = n
  python3 scripts/plot_nu_summary.py runs --asp 0.05 --ra 1e9  # only those runs
  python3 scripts/plot_nu_summary.py runs --trials latest      # only the highest trial of each case
  python3 scripts/plot_nu_summary.py runs --loglog             # Nu vs n on log-log axes
  python3 scripts/plot_nu_summary.py runs --x Ra --n 1 --panel n   # conducting and insulating, Nu vs Ra
  python3 scripts/plot_nu_summary.py runs --wall i             # only the insulating runs
  python3 scripts/plot_nu_summary.py runs --x Ra --n 1 --wall i --no-loglog   # one figure each, n = 1 only
  python3 scripts/plot_nu_summary.py runs --x Ra --n 1 --wall i --no-loglog --size 10 6   # other size
  python3 scripts/plot_nu_summary.py runs --x Ra --n 1 --wall i --state-gap 0.02         # finer states
Options:
  --x {n,Ra,asp}          x axis (default n)
  --panel {n,Ra,asp}      one panel per value of this (default: asp, or Ra when --x asp);
                          the remaining parameter sets the colour
  --nu {hot,cold,vol,plates}   which Nusselt number (default hot; plates = mean of hot and cold)
  --avg-frac F            average over the last fraction F of the simulated time (default 0.2)
  --last                  use the last value instead of an average
  --trials {all,latest,mean}   which runs NAME.png shows: all trials (default) or only the
                          highest trial of each case; mean: write only NAME_mean.png
  --asp/--ra/--n V [V ...]     keep only these values
  --wall {c,i} [...]      keep only conducting (c) or insulating (i) sidewall runs (default both)
  --loglog / --no-loglog  switch log-log axes on (both axes logarithmic) or off (both linear,
                          apart from --logy); without either switch: log-log for --x Ra, a log x
                          axis for --x asp over a wide range, linear otherwise
  --logy                  logarithmic Nu axis only
  --out NAME              output file names (default <folder holding runs_dir>/nu_summary)
  --size W H              size of ONE panel in inches (default 10 6.5); a figure with several
                          panels grows accordingly
  --ms S                  marker size of the single runs (default 2)
  --state-gap G           states: a jump of more than G x Nu between two neighbouring sorted
                          trials of a case starts a new state (default 0.03 = 3 %)
  --state-spread S        states: a state may spread over at most S x Nu (default 0.015); if a
                          group is wider, the case is drawn grey as "no clear states"
  --min-trials K          states: classify only cases with at least K stabilized trials (default 3)
  --no-states             do not write NAME_states.png
  --combined              put all panels in one figure (as before) instead of one figure each
  --show                  also open the figures in interactive windows

Markers: filled circles = finished runs (Nu stabilized, end time or max_steps reached), open
circles = stopped at the wall time or still running (no STATUS file).  In NAME_mean.png each
circle is the average of the trials of a case, error bar = standard error of that average
(2 or more trials).  When one panel holds both conducting and insulating runs, the insulating
ones have a black rim.
The averages are also written to NAME_mean.csv.  Diverged runs and runs with too few samples
are listed in the table but not plotted.

States (NAME_states.png, NAME_states.csv): only runs whose Nu stabilized are sorted into states
(the others are drawn as open grey markers).  The stabilized trials of one case (same aspect
ratio, Ra, n and sidewall) are sorted by Nu and split wherever two neighbours differ by more
than --state-gap;
each group is one state if it is narrower than --state-spread, otherwise the case is drawn grey
("no clear states": the trials are scattered or not settled).  The states of neighbouring
cases along the x axis are then joined into branches: a case with a single state continues the
branch of a preceding single-state case; otherwise a state joins the branch whose extrapolated
value is closest, if within 4 %, or starts a new branch.  Branches are
numbered from the lowest Nu.  This is a heuristic: check it against the single runs, and tune
--state-gap / --state-spread if states are merged or split wrongly.
The script also checks the name against the run's log/run.log (total Ra = Ra x n^4 there, and
sidewall_thermal) and warns about a mismatch.
"""
import os


def default_runs_dir():
    """The runs folder: $RBC_RUNS if set; else /scratch1/<user>/rbc3d/runs if that folder exists
    (runs live on scratch1, which has a 10 TB quota, instead of the 100 GB home1); else runs."""
    env = os.environ.get("RBC_RUNS")
    if env:
        return env
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    s = os.path.join("/scratch1", user, "rbc3d", "runs")
    return s if user and os.path.isdir(s) else "runs"


# Login nodes limit the threads per user; keep numpy's OpenBLAS to one thread.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, re, argparse, csv
import numpy as np, matplotlib

NAME_RE = re.compile(r"^Asp(\d+)_Ra(\d+(?:\.\d+)?[eE][+-]?\d+)(?:_([ci]))?_n(\d+)(?:-(\d+))?$")
WALL = {"c": "conducting", "i": "insulating"}
NU_COL = {"hot": 1, "cold": 2, "vol": 3}
LABEL = {"n": "number of cells n", "Ra": "total Ra", "asp": "container aspect ratio $\\Gamma$"}
SYMBOL = {"n": "n", "Ra": "Ra$_{total}$", "asp": "$\\Gamma$"}

def top_dir(runs_dir):
    """The folder that holds the runs folder (rbc3d/): summary plots, tables and logs go there."""
    return os.path.dirname(os.path.abspath(runs_dir.rstrip("/") or "/"))


def log_file(runs_dir, name, move=True):
    """Path of a log or summary file in top_dir(runs_dir).  A copy left inside runs/ by an older
    version of the scripts is moved there, or its lines are added to the one already there, when
    move is True; with move=False (dry runs) nothing is moved and the old file is returned if it is
    the only one."""
    new = os.path.join(top_dir(runs_dir), name)
    old = os.path.join(runs_dir, name)
    if not os.path.isfile(old) or os.path.abspath(old) == os.path.abspath(new):
        return new
    if not move:
        return new if os.path.exists(new) else old
    if not os.path.exists(new):
        os.replace(old, new)
        print("moved %s -> %s" % (old, new))
        return new
    with open(new) as f:
        text = f.read()
    with open(old) as f:
        extra = f.read().splitlines()
    have = text.splitlines()
    if extra and have and extra[0] == have[0]:
        extra = extra[1:]                       # same header
    seen = set(have)
    add = [l for l in extra if l and l not in seen]
    if add:
        with open(new, "a") as f:
            f.write(("" if not text or text.endswith("\n") else "\n") + "\n".join(add) + "\n")
    os.remove(old)
    print("merged %s into %s" % (old, new))
    return new


def load_series(fn):
    """Time series rows, skipping comments and any incomplete line (a running job may be in the
    middle of writing one): keeps the rows with the most common number of columns."""
    rows = []
    with open(fn) as f:
        for line in f:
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


def parse_name(name):
    """(aspect, Ra, n_cells, trial, wall) from a directory name, or None; wall is "c" or "i"."""
    m = NAME_RE.match(name)
    if not m:
        return None
    a, ra, wall, n, tr = m.groups()
    asp = float(a[0] + "." + a[1:]) if len(a) > 1 else float(a)
    return asp, parse_ra(ra), int(n), int(tr) if tr else 1, wall or "c"


def parse_ra(s):
    """Rayleigh number from a name: the decimal point of the mantissa is implied after its first
    digit (95e8 = 9.5e8, 1e9 = 1e9); a mantissa written with a point is used as it is."""
    mant, ex = re.split(r"[eE]", s, maxsplit=1)
    if "." not in mant and len(mant) > 1:
        mant = mant[0] + "." + mant[1:]
    return float(mant) * 10.0 ** int(ex)


def read_keyvals(fn, keys):
    """First 'key = value' of each key in a text file (run.log, STATUS)."""
    out = {}
    try:
        with open(fn, errors="replace") as f:
            for line in f:
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                if k in keys and k not in out:
                    out[k] = v.split("#")[0].strip()
    except OSError:
        pass
    return out


def batch_mean(x, nb=10):
    """Mean and batch-means standard error (nan if too few samples)."""
    x = np.asarray(x)
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) < 2 * nb:
        return float(x.mean()), float("nan")
    bm = x[: len(x) // nb * nb].reshape(nb, -1).mean(1)
    return float(x.mean()), float(bm.std(ddof=1) / np.sqrt(nb))


def summarize(rd, which, avg_frac, last):
    """Final Nu of one run: dict with nu, err, t_end, samples, status."""
    fn = os.path.join(rd, "timeseries", "nusselt.dat")
    st = read_keyvals(os.path.join(rd, "STATUS"), {"reason", "time"})
    reason = st.get("reason", "running or no STATUS")
    res = dict(nu=float("nan"), err=float("nan"), t_end=float("nan"), samples=0, reason=reason)
    if not os.path.exists(fn):
        res["reason"] = "no nusselt.dat"
        return res
    d = load_series(fn)
    if d.shape[0] == 0 or d.shape[1] < 4:
        res["reason"] = "empty nusselt.dat"
        return res
    t = d[:, 0]
    nu = 0.5 * (d[:, 1] + d[:, 2]) if which == "plates" else d[:, NU_COL[which]]
    ok = np.isfinite(nu)
    t, nu = t[ok], nu[ok]
    if len(t) == 0:
        res["reason"] = "no finite Nu"
        return res
    res["t_end"] = float(t[-1])
    if last:
        res.update(nu=float(nu[-1]), samples=1)
    else:
        m = t >= t[-1] - avg_frac * (t[-1] - t[0])
        res["nu"], res["err"] = batch_mean(nu[m])
        res["samples"] = int(m.sum())
    return res


def check_name(name, ra_total, asp, n, wall, logfile):
    """Warn when the name disagrees with the parameters in the run's log.  The name carries the
    total Rayleigh number of the whole stack; run.log holds the per-cell Ra (height H, temperature
    difference dT_total/n), and Ra_total = Ra_cell * n^4 (height n H, temperature difference n dT).
    The name's aspect ratio is the whole container's; run.log holds a cell's, n times larger."""
    kv = read_keyvals(logfile, {"Ra", "aspect_ratio", "n_cells", "sidewall_thermal"})
    if "sidewall_thermal" in kv and kv["sidewall_thermal"] != WALL[wall]:
        print(f"WARNING {name}: name says {WALL[wall]} sidewall but run.log says "
              f"sidewall_thermal = {kv['sidewall_thermal']}")
    try:
        if "n_cells" in kv and int(float(kv["n_cells"])) != n:
            print(f"WARNING {name}: name says n = {n} but run.log says n_cells = {kv['n_cells']}")
        if "Ra" in kv:
            ra_log = float(kv["Ra"]) * n ** 4
            if abs(ra_log - ra_total) > 1e-3 * ra_total:
                print(f"WARNING {name}: name says total Ra = {ra_total:g} but run.log gives "
                      f"Ra_cell x n^4 = {kv['Ra']} x {n}^4 = {ra_log:.4g}")
        if "aspect_ratio" in kv:
            g = float(kv["aspect_ratio"])
            if abs(g / n - asp) > 1e-3 * asp:
                print(f"WARNING {name}: name says container aspect ratio = {asp:g} but run.log gives "
                      f"aspect_ratio / n = {kv['aspect_ratio']} / {n} = {g / n:.4g}")
    except ValueError:
        pass


def finished(reason):
    r = reason.lower()
    return ("stabilized" in r) or ("end time" in r) or ("max_steps" in r)


def main():
    ap = argparse.ArgumentParser(description="Final Nu of all runs vs n, Ra or aspect ratio",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("runs_dir", nargs="?", default=default_runs_dir())
    ap.add_argument("--x", choices=["n", "Ra", "asp"], default="n")
    ap.add_argument("--panel", choices=["n", "Ra", "asp"])
    ap.add_argument("--nu", choices=["hot", "cold", "vol", "plates"], default="hot")
    ap.add_argument("--avg-frac", type=float, default=0.2)
    ap.add_argument("--last", action="store_true")
    ap.add_argument("--trials", choices=["all", "latest", "mean"], default="all")
    ap.add_argument("--asp", type=float, nargs="+")
    ap.add_argument("--ra", type=float, nargs="+")
    ap.add_argument("--n", type=int, nargs="+")
    ap.add_argument("--wall", nargs="+", choices=["c", "i"])
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--loglog", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--out")
    ap.add_argument("--size", type=float, nargs=2, default=[10.0, 6.5], metavar=("W", "H"))
    ap.add_argument("--ms", type=float, default=2.0)
    ap.add_argument("--state-gap", type=float, default=0.03)
    ap.add_argument("--state-spread", type=float, default=0.015)
    ap.add_argument("--min-trials", type=int, default=3)
    ap.add_argument("--no-states", action="store_true")
    ap.add_argument("--combined", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    show = a.show
    if show and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("--show: no display available here; writing the PNG only")
        show = False
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter

    if not os.path.isdir(a.runs_dir):
        sys.exit(f"no directory {a.runs_dir}")
    xk = a.x
    pk = a.panel or ("Ra" if xk == "asp" else "asp")
    if pk == xk:
        sys.exit("--panel must differ from --x")
    ck = ({"n", "Ra", "asp"} - {xk, pk}).pop()
    close = lambda v, vals: any(abs(v - w) <= 1e-9 * max(abs(w), 1e-300) for w in vals)

    # ---- collect ---------------------------------------------------------------------------
    runs, skipped = [], []
    for name in sorted(os.listdir(a.runs_dir)):
        rd = os.path.join(a.runs_dir, name)
        if not os.path.isdir(rd):
            continue
        p = parse_name(name)
        if p is None:
            skipped.append(name)
            continue
        asp, ra, n, tr, wall = p
        if (a.asp and not close(asp, a.asp)) or (a.ra and not close(ra, a.ra)) or (a.n and n not in a.n) \
                or (a.wall and wall not in a.wall):
            continue
        r = dict(name=name, asp=asp, Ra=ra, n=n, trial=tr, wall=wall)
        r.update(summarize(rd, a.nu, a.avg_frac, a.last))
        check_name(name, ra, asp, n, wall, os.path.join(rd, "log", "run.log"))
        runs.append(r)
    if skipped:
        print(f"skipped {len(skipped)} directories not named Asp<a>_Ra<Ra>[_c|_i]_n<n>[-<trial>]: " + ", ".join(skipped))
    if not runs:
        sys.exit(f"no matching runs in {a.runs_dir}")

    # ---- table -----------------------------------------------------------------------------
    runs.sort(key=lambda r: (r["asp"], r["Ra"], r["n"], r["wall"], r["trial"]))
    out = a.out or os.path.join(top_dir(a.runs_dir), "nu_summary")
    nu_name = f"Nu_{a.nu}"
    with open(out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "aspect_ratio", "Ra", "n_cells", "sidewall", "trial", nu_name, "std_error", "t_end", "samples", "status"])
        for r in runs:
            w.writerow([r["name"], r["asp"], f"{r['Ra']:g}", r["n"], WALL[r["wall"]], r["trial"], f"{r['nu']:.6g}",
                        f"{r['err']:.3g}", f"{r['t_end']:.6g}", r["samples"], r["reason"]])
    how = "last value" if a.last else f"mean over the last {a.avg_frac:.0%} of the run"
    print(f"{nu_name} ({how}):")
    print(f"{'run':28s} {'Gamma':>7s} {'Ra':>9s} {'n':>3s} {'wall':>4s} {'trial':>5s} {nu_name:>10s} {'+/-':>8s} {'t_end':>9s}  status")
    for r in runs:
        print(f"{r['name']:28s} {r['asp']:7.4g} {r['Ra']:9.3g} {r['n']:3d} {r['wall']:>4s} {r['trial']:5d} "
              f"{r['nu']:10.5g} {r['err']:8.2g} {r['t_end']:9.4g}  {r['reason']}")
    print("wrote", out + ".csv")

    # ---- which points to plot --------------------------------------------------------------
    good = [r for r in runs if np.isfinite(r["nu"]) and "diverged" not in r["reason"]]
    groups = {}
    for r in good:
        groups.setdefault((r["asp"], r["Ra"], r["n"], r["wall"]), []).append(r)
    if not groups:
        sys.exit("nothing to plot (no run has a finite Nu)")
    pts, avgs = [], []          # pts: single runs (dots); avgs: average of the trials of a case (triangles)
    for (asp, ra, n, wall), rs in sorted(groups.items()):
        rs.sort(key=lambda r: r["trial"])
        pts += [rs[-1]] if a.trials == "latest" else rs
        v = np.array([r["nu"] for r in rs])
        avgs.append(dict(asp=asp, Ra=ra, n=n, wall=wall, nu=float(v.mean()), ntr=len(rs),
                         err=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"),
                         spread=float(v.max() - v.min())))
    with open(out + "_mean.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["aspect_ratio", "Ra", "n_cells", "sidewall", "trials", f"mean_{nu_name}", "std_error_of_mean", "max_minus_min"])
        for m in avgs:
            w.writerow([m["asp"], f"{m['Ra']:g}", m["n"], WALL[m["wall"]], m["ntr"], f"{m['nu']:.6g}", f"{m['err']:.3g}", f"{m['spread']:.3g}"])
    print(f"\naverage of the trials of each case (diverged runs left out):")
    print(f"{'Gamma':>7s} {'Ra':>9s} {'n':>3s} {'wall':>4s} {'trials':>6s} {'mean ' + nu_name:>14s} {'+/-':>8s}")
    for m in avgs:
        print(f"{m['asp']:7.4g} {m['Ra']:9.3g} {m['n']:3d} {m['wall']:>4s} {m['ntr']:6d} {m['nu']:14.5g} {m['err']:8.2g}")
    print("wrote", out + "_mean.csv")
    show_dots, show_avg = a.trials in ("all", "latest"), a.trials in ("all", "mean")

    # ---- plot ------------------------------------------------------------------------------
    pvals = sorted({m[pk] for m in avgs})
    cvals = sorted({m[ck] for m in avgs})
    walls = sorted({m["wall"] for m in avgs})
    # every marker is a circle; when one panel holds both sidewall kinds, insulating runs get a black rim
    EDGE = {"c": None, "i": "black" if len(walls) > 1 else None}
    cmap = plt.get_cmap("viridis")
    colour = {v: cmap(0.85 * i / max(len(cvals) - 1, 1)) for i, v in enumerate(cvals)}
    fmt = {"n": lambda v: f"{v:d}", "Ra": lambda v: f"{v:.3g}", "asp": lambda v: f"{v:g}"}
    W, H = a.size
    if a.loglog is True:                 # switched on: both axes logarithmic
        logx = logy = True
    elif a.loglog is False:              # switched off: linear (only --logy makes Nu logarithmic)
        logx, logy = False, a.logy
    else:                                # automatic, as before
        logx = xk == "Ra" or (xk == "asp" and len(cvals) and max(p["asp"] for p in pts) / min(p["asp"] for p in pts) > 8)
        logy = a.logy or xk == "Ra"
    AVG_COLOUR = "tab:red"
    figures = []

    def new_figure(npanels):
        ncol = min(3, npanels); nrow = (npanels + ncol - 1) // ncol
        fig, axes = plt.subplots(nrow, ncol, figsize=(W * ncol, H * nrow), squeeze=False)
        for ax in list(axes.flat)[npanels:]:
            ax.set_visible(False)
        return fig, list(axes.flat)[:npanels]

    def style_axes(ax, xs_used):
        ax.set_xlabel(LABEL[xk]); ax.set_ylabel(nu_name.replace("_", " "))
        if logx:
            ax.set_xscale("log")
            if xk == "n":                # label the cell numbers that are plotted
                ns = sorted(set(xs_used))
                ax.set_xticks(ns); ax.set_xticklabels([str(v) for v in ns])
                ax.xaxis.set_minor_formatter(NullFormatter())
            elif xk == "asp":
                ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        if xk == "n" and not logx:
            ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.3)

    def save(fig, name, title):
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(name, dpi=150)
        figures.append(fig)
        print("wrote", name)

    def tag(key, v):
        """Short file-name tag for one panel value, e.g. n1, Ra3e8, asp0.05."""
        t = fmt[key](v).replace("e+0", "e").replace("e+", "e").replace("e-0", "e-")
        return {"n": "n", "Ra": "Ra", "asp": "asp"}[key] + t

    def emit(items, draw, item_tag, suffix, title):
        """Draw every item in its own figure NAME_<tag><suffix>.png (default), or all of them as
        panels of one figure NAME<suffix>.png (--combined, or when there is only one item)."""
        if a.combined or len(items) == 1:
            fig, axes = new_figure(len(items))
            for ax, it in zip(axes, items):
                draw(ax, it)
            save(fig, out + suffix + ".png", title)
        else:
            for it in items:
                fig, axes = new_figure(1)
                draw(axes[0], it)
                save(fig, out + "_" + item_tag(it) + suffix + ".png", title)

    # 1) every run, small dots -----------------------------------------------------------------
    def draw_runs(ax, pv):
            sub = [p for p in pts if p[pk] == pv]
            for cv in cvals:
                for wl in walls:
                    s_ = [p for p in sub if p[ck] == cv and p["wall"] == wl]
                    if not s_:
                        continue
                    for p in s_:
                        done = finished(p["reason"])
                        ax.plot(p[xk], p["nu"], "o", ms=a.ms, color=colour[cv], mfc=colour[cv] if done else "white",
                                mec=EDGE[wl] or colour[cv], mew=0.6, alpha=0.8, ls="none", zorder=3)
                    ax.plot([], [], "o", ms=5, color=colour[cv], mec=EDGE[wl] or colour[cv], ls="none",
                            label=f"{SYMBOL[ck]} = {fmt[ck](cv)}" + (f", {WALL[wl]}" if len(walls) > 1 else ""))
            ax.plot([], [], "o", ms=5, color="0.4", mfc="white", ls="none", label="open: wall time / running")
            ax.set_title(f"{SYMBOL[pk]} = {fmt[pk](pv)}")
            style_axes(ax, [p[xk] for p in sub])
            ax.legend(fontsize=8)

    if a.trials != "mean":
        emit(pvals, draw_runs, lambda pv: tag(pk, pv), "", f"Final {nu_name} ({how})\nevery run" +
             (" (latest trial of each case)" if a.trials == "latest" else ""))

    # 2) averages of the trials -----------------------------------------------------------------
    def draw_mean(ax, pv):
        asub = [m for m in avgs if m[pk] == pv]
        for cv in cvals:
            for wl in walls:
                ms_ = sorted([m for m in asub if m[ck] == cv and m["wall"] == wl], key=lambda m: m[xk])
                if not ms_:
                    continue
                ax.plot([], [], "o", ms=5, color=colour[cv], mec=EDGE[wl] or colour[cv], ls="none",
                        label=f"{SYMBOL[ck]} = {fmt[ck](cv)}" + (f", {WALL[wl]}" if len(walls) > 1 else ""))
                for m in ms_:
                    ax.errorbar(m[xk], m["nu"], yerr=m["err"] if np.isfinite(m["err"]) else None, fmt="o",
                                ms=a.ms + 1.5, color=colour[cv], mec=EDGE[wl] or colour[cv], mew=0.6,
                                elinewidth=0.8, capsize=2, zorder=4)
        ax.set_title(f"{SYMBOL[pk]} = {fmt[pk](pv)}")
        style_axes(ax, [m[xk] for m in asub])
        ax.legend(fontsize=8)

    emit(pvals, draw_mean, lambda pv: tag(pk, pv), "_mean", f"Average of the trials of each case ({nu_name}, {how})\n"
         "error bar = standard error of the average")

    # 3) states ---------------------------------------------------------------------------------
    if not a.no_states:
        def split_states(rs):
            """Sorted trials of one case -> list of groups (lists of runs), or None if not clear."""
            rs = sorted(rs, key=lambda r: r["nu"])
            groups_, cur = [], [rs[0]]
            for r in rs[1:]:
                if r["nu"] - cur[-1]["nu"] > a.state_gap * abs(cur[-1]["nu"]):
                    groups_.append(cur); cur = [r]
                else:
                    cur.append(r)
            groups_.append(cur)
            for g in groups_:
                if g[-1]["nu"] - g[0]["nu"] > a.state_spread * abs(g[0]["nu"]):
                    return None
            return groups_

        series = {}
        for (asp, ra, n, wall), rs in groups.items():
            key = (dict(asp=asp, Ra=ra, n=n)[pk], dict(asp=asp, Ra=ra, n=n)[ck], wall)
            series.setdefault(key, []).append((dict(asp=asp, Ra=ra, n=n)[xk], rs))
        state_rows, panels = [], []
        for key in sorted(series):
            cases = sorted(series[key], key=lambda c: c[0])
            branches = []            # each: list of (x, mean Nu, runs)
            grey = []                # (x, runs, why) of runs that are not sorted into states
            single = None            # branch of the previous case if that case had one state only
            for x, rs in cases:
                settled = [r for r in rs if "stabilized" in r["reason"].lower()]
                others = [r for r in rs if r not in settled]
                if others:           # stopped at the end time / wall time or still running: not settled
                    grey.append((x, others, "unsettled"))
                parts = split_states(settled) if len(settled) >= a.min_trials else None
                if parts is None:
                    if settled:
                        grey.append((x, settled, "few" if len(settled) < a.min_trials else "unclear"))
                    single = None
                    continue
                if len(parts) == 1 and single is not None:      # one state follows one state: same branch
                    branches[single].append((x, float(np.mean([r["nu"] for r in parts[0]])), parts[0]))
                    continue
                cand = []
                for gi, g in enumerate(parts):
                    mu = float(np.mean([r["nu"] for r in g]))
                    for bi, b in enumerate(branches):
                        (x1, y1, _), (x0, y0) = b[-1], ((b[-2][0], b[-2][1]) if len(b) > 1 else (None, None))
                        pred = y1 + (y1 - y0) / (x1 - x0) * (x - x1) if x0 is not None and x1 != x0 else y1
                        d = abs(mu - pred) / abs(pred)
                        if d < 0.04:
                            cand.append((d, gi, bi, mu))
                used_g, used_b, assign = set(), set(), {}
                for d, gi, bi, mu in sorted(cand):
                    if gi in used_g or bi in used_b:
                        continue
                    used_g.add(gi); used_b.add(bi); assign[gi] = bi
                for gi, g in enumerate(parts):
                    mu = float(np.mean([r["nu"] for r in g]))
                    if gi in assign:
                        branches[assign[gi]].append((x, mu, g))
                    else:
                        branches.append([(x, mu, g)])
                        assign[gi] = len(branches) - 1
                single = assign[0] if len(parts) == 1 else None
            if not branches:
                continue
            # number the branches from the lowest Nu (compared where they are first seen)
            branches.sort(key=lambda b: (np.mean([y for _, y, _ in b]), b[0][0]))
            panels.append((key, branches, grey))
            for bi, b in enumerate(branches):
                for x, mu, g in b:
                    for r in g:
                        state_rows.append([r["name"], f"{r[xk]:g}", bi + 1, f"{mu:.6g}", len(g), f"{r['nu']:.6g}"])
            WHY = {"few": "too few stabilized trials", "unclear": "no clear states", "unsettled": "not stabilized"}
            for x, rs, why in grey:
                for r in rs:
                    state_rows.append([r["name"], f"{r[xk]:g}", WHY[why], "", len(rs), f"{r['nu']:.6g}"])
        if panels:
            with open(out + "_states.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["run", xk, "state_branch", "state_mean_Nu", "trials_in_state", nu_name])
                w.writerows(sorted(state_rows, key=lambda r: (r[1], str(r[2]))))
            print("wrote", out + "_states.csv")
            bcol = plt.get_cmap("tab10")

            def draw_states(ax, panel):
                (pv, cv, wl), branches, grey = panel
                mk = "o"
                for x, rs, why in grey:
                    for r in rs:
                        ax.plot(x, r["nu"], mk, ms=a.ms + 1, color="0.6", mfc="white" if why == "unsettled" else "0.6",
                                mew=0.6, alpha=0.8, zorder=2)
                if any(w != "unsettled" for _, _, w in grey):
                    ax.plot([], [], mk, ms=5, color="0.6", ls="none", label="no clear states, or fewer than %d stabilized trials" % a.min_trials)
                if any(w == "unsettled" for _, _, w in grey):
                    ax.plot([], [], mk, ms=5, color="0.6", mfc="white", ls="none", label="not stabilized (end time, wall time, running)")
                for bi, b in enumerate(branches):
                    c = bcol(bi % 10)
                    for x, mu, g in b:
                        for r in g:
                            ax.plot(x, r["nu"], mk, ms=a.ms + 1.5, color=c, mew=0.6, alpha=0.85, zorder=3)
                    ntr = sum(len(g) for _, _, g in b)
                    ax.plot([], [], mk, ms=5, color=c, ls="none", label=f"state {bi + 1}: {len(b)} case(s), {ntr} run(s)")
                ax.set_title(f"{SYMBOL[pk]} = {fmt[pk](pv)}, {SYMBOL[ck]} = {fmt[ck](cv)}, {WALL[wl]}")
                style_axes(ax, [x for b in branches for x, _, _ in b] + [x for x, _, _ in grey])
                ax.legend(fontsize=8)

            emit(panels, draw_states, lambda p: "%s_%s_%s" % (tag(pk, p[0][0]), tag(ck, p[0][1]), p[0][2]), "_states", f"Flow states ({nu_name}, {how}): stabilized trials of each case split where Nu "
                 f"jumps by more than {a.state_gap:.0%}\n(a state spreads at most {a.state_spread:.1%}); "
                 "colour = state, followed across cases; the grouping is automatic, check it against the single runs")
        else:
            print("states: no case with at least %d trials and clear states; NAME_states.png not written" % a.min_trials)
    if show:
        plt.show()

if __name__ == "__main__":
    main()
