#!/usr/bin/env python3
"""Summary figures for the presentation / paper, made from all runs in a runs folder.

  1  Nu vs Ra       every run (no averaging), colour = number of cells n (Okabe-Ito colours);
                    one figure for the insulating and one for the conducting sidewall
  2  Nu vs n        every run of the Ra values that have most of n = 1..10 (at least --min-n
                    different n), drawn at the exact n; colour = Ra; one figure per sidewall
  3  twist          n = 1 and n = 2, insulating, stabilized runs: Nu against the twist of the
                    m = 1 circulation in the final snapshot (how far the direction of the up-flow turns
                    from the bottom to the top of a cell; for n = 2 each cell is a separate point);
                    colour = Ra
  4  flow states    n = 1 and n = 2 (--states-n): only runs whose Nu STABILIZED (runs that reached
                    their end time, stopped at the wall time or are still running are left out);
                    the stabilized trials of each Ra are split into states where Nu jumps by more
                    than --state-gap, and states are followed across Ra by their Nu and (insulating)
                    a twist check (a state may not continue a branch of clearly different twist);
                    a state's trend is extended at most 2 of its own Ra steps, so states are not
                    linked across long gaps
  5  POD          proper orthogonal decomposition ACROSS runs, one for n = 1 and one for n = 2
                    (insulating, stabilized, final snapshot): the patterns in which the final flows of
                    the runs differ from their average.  Before the POD every flow is interpolated to a
                    common grid (--pod-nz points per cell in z), rotated so that its circulation points
                    the same way at the middle of the bottom cell, mirrored so that it twists the same
                    way (both are arbitrary, not physical differences) and scaled to the same kinetic
                    energy (so the modes show differences of shape, not of strength).  Figures: the
                    energy of each mode; the average flow and the leading modes (vertical velocity in a
                    vertical section through the axis, and a horizontal section at the middle of the
                    bottom cell with the horizontal velocity as arrows); and each run's amplitude of
                    the leading modes against its Nu (colour = Ra)
  6  grid in 3D     the cylinder grid of n = 1..10 at one Ra (--grid-ra), each seen from above,
                    from the side and at an angle from the top; plus side-by-side overviews

Ra is the TOTAL Rayleigh number of the whole container, as in the run names (per cell:
Ra / n^4).  Nu of a run = time average over the last 20 % of its simulated time (--avg-frac;
the same as plot_nu_summary.py), from the hot plate by default (--nu).
Only FINISHED runs are drawn (Nu stabilized, end time or max_steps reached; figures 3-5 use the
stabilized runs only): runs that stopped at the wall time, diverged or are still running are left out.

Usage (on the Mac from /Volumes/Haeil_SSD/simulations/rbc3d, or on Discovery from rbc/):
  python3 scripts/make_figures.py [runs_dir] [options]
  (runs_dir default: /scratch1/$USER/rbc3d/runs if that folder exists, else runs)
Examples:
  python3 scripts/make_figures.py                       # all figures
  python3 scripts/make_figures.py --fig 1 2             # only figures 1 and 2
  python3 scripts/make_figures.py --fig 6 --grid-ra 2.5e8 --stretch 4   # grids, radius x 4
Options:
  --fig N [N ...]          which figures (default 1 2 3 4 5 6)
  --out-dir DIR            where the figures go (default: figures/ in the folder that holds
                           runs_dir, e.g. rbc3d/figures); each kind gets its own subfolder:
                           fig1_nu_vs_ra/, fig2_nu_vs_n/, fig3_twist/, fig4_states/, fig5_pod/,
                           fig6_grid/ (the tables of all runs and the caches stay in DIR)
  --nu {hot,cold,vol,plates}   which Nusselt number (default hot)
  --avg-frac F             average over the last fraction F of the simulated time (default 0.2)
  --size W H               figure size in inches for figures 1, 2, 4 (default 10 6.5)
  --ms S                   marker size (default 4)
  --dpi D                  resolution of the PNG files (default 200)
  --logx / --no-logx       log Ra axis in figure 1 (default: only when Ra spans > 4x)
  --logy                   log Nu axis in figures 1, 2, 4
  --min-n K                figure 2: a Ra value needs runs with at least K different n (default 6)
  --states-n N [N ...]     figure 4: which n (default 1 2)
  --state-gap G, --state-spread S, --min-trials K   figure 4 state splitting (defaults 0.03,
                           0.015, 3; see plot_nu_summary.py)
  --pod-nz K               figure 5: points per cell in z of the common grid (default 128)
  --pod-modes K            figure 5: how many modes to draw (default 4)
  --grid-ra RA             figure 6: total Ra of the runs whose grid is drawn (default 3e8)
  --grid-wall {i,c}        figure 6: sidewall of those runs (default i)
  --stretch K              figure 6: draw the radius K times larger (default 1 = true proportions;
                           the container is 20 times taller than wide)
  --max-rings M            figure 6: draw at most about M horizontal grid lines per container
                           (every k-th z face; plates and interfaces always) (default 160)
  --no-cache               recompute every run's Nu (normally kept in DIR/nu_cache.csv and
                           reused while a run's nusselt.dat and STATUS are unchanged)
Also written: DIR/runs_nu.csv (every run with its Nu), and next to their figures the twist of
each run (fig3_twist/*.csv), the state of each run (fig4_states/*.csv) and the mode amplitudes
(fig5_pod/*_amplitudes.csv).
Figures 3 and 5 read the last snapshot of every stabilized n = 1 and n = 2 run (a few GB);
the twists are kept in DIR/twist_cache.csv.
Needs numpy and matplotlib; reads plot_nu_summary.py and plot_grid.py from the same folder.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, csv, importlib.util, math, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PNS = load_module("plot_nu_summary")      # run names, default folder
PGR = load_module("plot_grid")            # the solver's grid (same formulas as src/grid.c)
WALL = {"i": "insulating", "c": "conducting"}
NU_COL = {"hot": 1, "cold": 2, "vol": 3}


# ---------------------------------------------------------------------------------------------
# colours: the Okabe-Ito palette (distinct for colour-blind readers too), circles only
BRIGHT = 0.20                             # mix every colour with this much white (slightly brighter)


def _bright(c, f=BRIGHT):
    from matplotlib.colors import to_rgb
    return tuple(x + (1.0 - x) * f for x in to_rgb(c))


_OI = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
OKABE_ITO = [_bright(c) for c in _OI]
EXTRA = [_bright(c) for c in ("#999999", "#882255")]   # 9th, 10th category (Okabe-Ito has 8 colours)
OI_ORDERED = [_bright(c) for c in ("#0072B2", "#56B4E9", "#009E73", "#F0E442", "#E69F00", "#D55E00", "#CC79A7",
                                   "#000000")]
MINOR = _bright("#666666")                # states with fewer than 5 runs
CELL = [_bright(c) for c in _OI if c != "#000000"]    # cell tints in figure 6 (black would hide the grid)


def oi(k):
    """Colour of category k (k = 0, 1, ...): blue, vermillion, green, purple, orange, sky blue, black,
    yellow, then grey and wine."""
    pal = OKABE_ITO + EXTRA
    return pal[k] if k < len(pal) else "#BBBBBB"


def oi_diverging():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("oi_div", [OKABE_ITO[0], "#FFFFFF", OKABE_ITO[1]])


# ---------------------------------------------------------------------------------------------
# final Nu of one run (fast: only the last part of nusselt.dat is read)
def read_tail_rows(fn, avg_frac, col):
    """(t, nu) of the rows in the last avg_frac of the simulated time, and t of the first row."""
    size = os.path.getsize(fn)
    with open(fn, "rb") as f:
        first = None
        for line in f:
            if line[:1] != b"#" and line.strip():
                first = line
                break
        if first is None:
            return None
        ncol = len(first.split())
        t0 = float(first.split()[0])
        # read backwards until the window start is passed
        block, data, t_last, need = 1 << 20, b"", None, None
        pos = size
        while pos > 0:
            step = min(block, pos)
            pos -= step
            f.seek(pos)
            data = f.read(step) + data
            lines = data.split(b"\n")
            body = lines[1:] if pos > 0 else lines            # first piece may be a partial line
            rows = [l for l in body if l and l[:1] != b"#"]
            if not rows:
                continue
            if t_last is None:
                for l in reversed(rows):
                    p = l.split()
                    if len(p) == ncol:
                        try:
                            t_last = float(p[0]); break
                        except ValueError:
                            pass
                if t_last is None:
                    continue
                need = t_last - avg_frac * (t_last - t0)
            p = rows[0].split()
            try:
                if len(p) == ncol and float(p[0]) < need:
                    break
            except ValueError:
                pass
            block *= 2
    good = []
    for l in rows:
        p = l.split()
        if len(p) != ncol:
            continue
        try:
            good.append((float(p[0]), float(p[col]) if col >= 0 else 0.5 * (float(p[1]) + float(p[2]))))
        except (ValueError, IndexError):
            continue
    if not good:
        return None
    a = np.array(good)
    return t0, a[:, 0], a[:, 1]


def batch_mean(x, nb=10):
    x = np.asarray(x)
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) < 2 * nb:
        return float(x.mean()), float("nan")
    bm = x[: len(x) // nb * nb].reshape(nb, -1).mean(1)
    return float(x.mean()), float(bm.std(ddof=1) / np.sqrt(nb))


def run_nu(rd, which, avg_frac):
    st = PNS.read_keyvals(os.path.join(rd, "STATUS"), {"reason", "time"})
    res = dict(nu=float("nan"), err=float("nan"), t_end=float("nan"),
               reason=st.get("reason", "running or no STATUS"))
    fn = os.path.join(rd, "timeseries", "nusselt.dat")
    if not os.path.exists(fn):
        res["reason"] = "no nusselt.dat"
        return res
    col = -1 if which == "plates" else NU_COL[which]
    got = read_tail_rows(fn, avg_frac, col)
    if got is None:
        res["reason"] = "empty nusselt.dat"
        return res
    t0, t, nu = got
    ok = np.isfinite(nu)
    t, nu = t[ok], nu[ok]
    if len(t) == 0:
        return res
    res["t_end"] = float(t[-1])
    m = t >= t[-1] - avg_frac * (t[-1] - t0)
    res["nu"], res["err"] = batch_mean(nu[m])
    return res


def stamp(path):
    try:
        s = os.stat(path)
        return "%d:%d" % (s.st_size, s.st_mtime_ns)
    except OSError:
        return "-"


def collect_runs(runs_dir, which, avg_frac, cache_fn, use_cache):
    cache = {}
    if use_cache and os.path.exists(cache_fn):
        with open(cache_fn, newline="") as f:
            for r in csv.DictReader(f):
                cache[r["run"]] = r
    runs, rows, n_new = [], [], 0
    names = sorted(os.listdir(runs_dir))
    t_start = time.time()
    for k, name in enumerate(names):
        p = PNS.parse_name(name)
        rd = os.path.join(runs_dir, name)
        if p is None or not os.path.isdir(rd):
            continue
        asp, ra, n, trial, wall = p
        key = "%s|%s|%s|%g" % (stamp(os.path.join(rd, "timeseries", "nusselt.dat")),
                               stamp(os.path.join(rd, "STATUS")), which, avg_frac)
        c = cache.get(name)
        if c and c.get("key") == key:
            res = dict(nu=float(c["nu"]), err=float(c["err"]), t_end=float(c["t_end"]), reason=c["reason"])
        else:
            res = run_nu(rd, which, avg_frac)
            n_new += 1
            if n_new % 200 == 0:
                print("  ... %d runs read (%.0f s)" % (n_new, time.time() - t_start), flush=True)
        r = dict(name=name, asp=asp, Ra=ra, n=n, trial=trial, wall=wall, **res)
        runs.append(r)
        rows.append([name, key, "%.10g" % r["nu"], "%.4g" % r["err"], "%.10g" % r["t_end"], r["reason"]])
    with open(cache_fn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "key", "nu", "err", "t_end", "reason"])
        w.writerows(rows)
    print("%d runs (%d read, %d from the cache)" % (len(runs), n_new, len(runs) - n_new))
    return runs


def finished(r):
    s = r["reason"].lower()
    return "stabilized" in s or "end time" in s or "max_steps" in s


def stabilized(r):
    return "stabilized" in r["reason"].lower()


# ---------------------------------------------------------------------------------------------
def style(ax, a, logx=False):
    ax.grid(True, color="0.88", lw=0.6)
    ax.set_axisbelow(True)
    if logx:
        ax.set_xscale("log")
    if a.logy:
        ax.set_yscale("log")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def sub_dir(out, name):
    """One folder per kind of figure inside the figures folder."""
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    return d


def save(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def nu_label(a):
    return {"hot": "Nu (hot plate)", "cold": "Nu (cold plate)", "vol": "Nu (volume)",
            "plates": "Nu (mean of the plates)"}[a.nu] + ", mean over the last %d %% of t" % round(100 * a.avg_frac)


def dot(ax, x, y, fc, ec, filled, ms, z=3):
    ax.plot(x, y, "o", ms=ms, mfc=fc if filled else "white", mec=fc if filled else ec, mew=0 if filled else 0.7,
            alpha=0.95, zorder=z, ls="none")                     # filled circles: no outline


def fig1(runs, a, out):
    for wall in ("i", "c"):
        rs = [r for r in runs if r["wall"] == wall and np.isfinite(r["nu"]) and finished(r)]
        if not rs:
            print("figure 1: no finished %s runs" % WALL[wall]); continue
        ns = sorted({r["n"] for r in rs})
        fig, ax = plt.subplots(figsize=a.size)
        for k, n in enumerate(ns):
            sel = [r for r in rs if r["n"] == n]
            fc, ec = oi(k), oi(k)
            dot(ax, [r["Ra"] for r in sel], [r["nu"] for r in sel], fc, ec, True, a.ms)
            ax.plot([], [], "o", ms=7, mfc=fc, mec=ec, ls="none", label="n = %d  (%d runs)" % (n, len(sel)))
        ras = [r["Ra"] for r in rs]
        logx = a.logx if a.logx is not None else max(ras) / min(ras) > 4
        style(ax, a, logx)
        ax.set_xlabel("Ra (whole container)")
        ax.set_ylabel(nu_label(a))
        ax.set_title("Nu vs Ra, %s sidewall: all %d finished runs (container aspect ratio 0.05)" % (WALL[wall], len(rs)))
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
        save(fig, os.path.join(sub_dir(out, "fig1_nu_vs_ra"), "fig1_nu_vs_ra_%s.png" % WALL[wall]), a.dpi)


def fig2(runs, a, out):
    for wall in ("i", "c"):
        rs = [r for r in runs if r["wall"] == wall and np.isfinite(r["nu"]) and finished(r)]
        by_ra = {}
        for r in rs:
            by_ra.setdefault(r["Ra"], set()).add(r["n"])
        keep = sorted(ra for ra, ns in by_ra.items() if len(ns) >= a.min_n)
        if not keep:
            print("figure 2: no %s Ra value with at least %d different n" % (WALL[wall], a.min_n)); continue
        fig, ax = plt.subplots(figsize=a.size)
        K = len(keep)
        for k, ra in enumerate(keep):
            sel = [r for r in rs if r["Ra"] == ra]
            fc, ec = oi(k), oi(k)
            dot(ax, [r["n"] for r in sel], [r["nu"] for r in sel], fc, ec, True, a.ms)
            ax.plot([], [], "o", ms=7, mfc=fc, mec=ec, ls="none",
                    label="Ra = %.4g  (n = %s)" % (ra, ",".join(str(n) for n in sorted(by_ra[ra]))
                                                  if len(by_ra[ra]) < 10 else "1-10"))
        style(ax, a)
        nmax = max(r["n"] for r in rs if r["Ra"] in keep)
        ax.set_xticks(range(1, nmax + 1))
        ax.set_xlabel("number of cells n")
        ax.set_ylabel(nu_label(a))
        ax.set_title("Nu vs n, %s sidewall: Ra values with at least %d different n (%d finished runs)"
                     % (WALL[wall], a.min_n, sum(1 for r in rs if r["Ra"] in keep)))
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9,
                  title="whole-container Ra")
        save(fig, os.path.join(sub_dir(out, "fig2_nu_vs_n"), "fig2_nu_vs_n_%s.png" % WALL[wall]), a.dpi)


# ---------------------------------------------------------------------------------------------
def split_states(rs, gap, spread):
    rs = sorted(rs, key=lambda r: r["nu"])
    groups, cur = [], [rs[0]]
    for r in rs[1:]:
        if r["nu"] - cur[-1]["nu"] > gap * abs(cur[-1]["nu"]):
            groups.append(cur); cur = [r]
        else:
            cur.append(r)
    groups.append(cur)
    for g in groups:
        if g[-1]["nu"] - g[0]["nu"] > spread * abs(g[0]["nu"]):
            return None
    return groups


def classify(cases, gap, spread, min_trials, max_jump=2.0, nu_tol=0.04, tw_tol=(150.0, 0.40)):
    """cases: sorted [(x, runs)] of stabilized runs -> (branches, unclear).
    The trials of each case are split into states where Nu jumps (split_states).  The states are
    followed across x as branches: a state continues the branch whose predicted Nu is closest
    (within nu_tol, relative).  A branch's Nu is predicted from its last two points, but the straight
    line is extended at most max_jump times the branch's own last step (further away the prediction
    stays there), so a short steep branch cannot be stretched across a long gap.  When the runs
    have a twist (r["tw"]), it is a veto: a state may not continue a branch whose recent twist
    differs by more than max(tw_tol[0] deg, tw_tol[1] x that twist) (twist scatters within a
    state, so it only rules out clearly different flows).  A single state that follows a single
    state continues its branch unless the twist rules it out."""
    def g_tw(g):
        v = [r["tw"] for r in g if r.get("tw") is not None]
        return float(np.median(v)) if v else None

    def predict(pts, x):
        """pts: [(x, y)] of one branch (y may be None) -> predicted y at x, or None."""
        pts = [(xi, yi) for xi, yi in pts if yi is not None]
        if not pts:
            return None
        x1, y1 = pts[-1]
        if len(pts) < 2:
            return y1
        x0, y0 = pts[-2]
        if x1 == x0:
            return y1
        dx = min(x - x1, max_jump * (x1 - x0))
        return y1 + (y1 - y0) / (x1 - x0) * dx

    def twist_ok(tw, b):
        recent = [t for t in (g_tw(g) for _, _, g in b[-2:]) if t is not None]
        if tw is None or not recent:
            return True
        ref = float(np.mean(recent))
        return abs(tw - ref) <= max(tw_tol[0], tw_tol[1] * abs(ref))

    def score(mu, tw, b, x):
        pnu = predict([(xi, yi) for xi, yi, _ in b], x)
        d = abs(mu - pnu) / abs(pnu)
        if d >= nu_tol or not twist_ok(tw, b):
            return None
        return d

    branches, unclear, single = [], [], None
    for x, rs in cases:
        parts = split_states(rs, gap, spread) if len(rs) >= min_trials else None
        if parts is None:
            unclear.append((x, rs, "few" if len(rs) < min_trials else "unclear"))
            single = None
            continue
        mus = [float(np.mean([r["nu"] for r in g])) for g in parts]
        tws = [g_tw(g) for g in parts]
        if len(parts) == 1 and single is not None and twist_ok(tws[0], branches[single]):
            branches[single].append((x, mus[0], parts[0]))
            continue
        cand = []
        for gi in range(len(parts)):
            for bi, b in enumerate(branches):
                sc = score(mus[gi], tws[gi], b, x)
                if sc is not None:
                    cand.append((sc, gi, bi))
        used_g, used_b, assign = set(), set(), {}
        for sc, gi, bi in sorted(cand):
            if gi in used_g or bi in used_b:
                continue
            used_g.add(gi); used_b.add(bi); assign[gi] = bi
        for gi, g in enumerate(parts):
            if gi in assign:
                branches[assign[gi]].append((x, mus[gi], g))
            else:
                branches.append([(x, mus[gi], g)])
                assign[gi] = len(branches) - 1
        single = assign[0] if len(parts) == 1 else None
    branches.sort(key=lambda b: (np.mean([y for _, y, _ in b]), b[0][0]))
    return branches, unclear


def fig4(runs, a, out):
    for wall in ("i", "c"):
        for n in a.states_n:
            rs = [r for r in runs if r["wall"] == wall and r["n"] == n and np.isfinite(r["nu"]) and stabilized(r)]
            if not rs:
                continue
            by = {}
            for r in rs:
                by.setdefault(r["Ra"], []).append(r)
            cases = sorted(by.items())
            if wall == "i" and n in (1, 2):           # twist of each run (from twist_cache.csv when possible)
                tw = {r["name"]: float(np.mean(r["twist"])) for r in final_flows(runs, n, a, out, False)}
                for r in rs:
                    r["tw"] = tw.get(r["name"])
            branches, unclear = classify(cases, a.state_gap, a.state_spread, a.min_trials)
            if not branches:
                print("figure 4: %s n = %d: no Ra with %d+ stabilized trials and clear states"
                      % (WALL[wall], n, a.min_trials)); continue
            fig, ax = plt.subplots(figsize=a.size)
            for x, g, why in unclear:
                dot(ax, [r["Ra"] for r in g], [r["nu"] for r in g], "0.78", "0.78", True, a.ms - 0.5, z=2)
            if unclear:
                ax.plot([], [], "o", ms=7, mfc="0.78", mec="0.78", ls="none",
                        label="stabilized, but no clear states (or < %d trials)" % a.min_trials)
            B = len(branches)
            rows = []
            size = [sum(len(g) for _, _, g in b) for b in branches]
            big = [bi for bi in sorted(range(B), key=lambda i: -size[i]) if size[bi] >= 5]
            colour = {bi: oi(k) for k, bi in enumerate(big)}          # most runs -> first colours
            minor_drawn = False
            for bi, b in enumerate(branches):
                fc = ec = colour.get(bi, MINOR)
                nr = 0
                for x, mu, g in b:
                    dot(ax, [r["Ra"] for r in g], [r["nu"] for r in g], fc, ec, True, a.ms)
                    nr += len(g)
                    rows += [[r["name"], "%g" % r["Ra"], bi + 1, "%.6g" % mu, len(g), "%.6g" % r["nu"],
                              "" if r.get("tw") is None else "%.1f" % r["tw"]] for r in g]
                if bi in colour:
                    ax.plot([], [], "o", ms=7, mfc=fc, mec=ec, ls="none",
                            label="state %d: %d Ra value(s), %d runs" % (bi + 1, len(b), nr))
                else:
                    minor_drawn = True
            if minor_drawn:                            # last in the legend
                ax.plot([], [], "o", ms=7, mfc=MINOR, mec=MINOR, ls="none", label="states with fewer than 5 runs")
            for x, g, why in unclear:
                rows += [[r["name"], "%g" % r["Ra"], "no clear states" if why == "unclear" else "too few trials",
                          "", len(g), "%.6g" % r["nu"], "" if r.get("tw") is None else "%.1f" % r["tw"]] for r in g]
            style(ax, a)
            ax.set_xlabel("Ra (whole container)")
            ax.set_ylabel(nu_label(a))
            n_left = sum(1 for r in runs if r["wall"] == wall and r["n"] == n and not stabilized(r))
            ax.set_title("Flow states, n = %d, %s sidewall: %d stabilized runs (%d not stabilized, not shown)\n"
                         "trials of one Ra split where Nu jumps by > %g %%; colour = state, followed across Ra by its "
                         "Nu%s" % (n, WALL[wall], len(rs), n_left, 100 * a.state_gap,
                                   " and twist" if any(r.get("tw") is not None for r in rs) else ""), fontsize=10)
            ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
            base = os.path.join(sub_dir(out, "fig4_states"), "fig4_states_n%d_%s" % (n, WALL[wall]))
            save(fig, base + ".png", a.dpi)
            with open(base + ".csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["run", "Ra", "state", "state_mean_Nu", "trials_in_state", "Nu", "twist_deg"])
                w.writerows(sorted(rows, key=lambda r: (float(r[1]), str(r[2]))))
            print("wrote", base + ".csv")


# ---------------------------------------------------------------------------------------------
# final snapshots: twist (figure 3) and proper orthogonal decomposition (figure 5)
def read_vtk(fn):
    """Coordinates and velocity of a solver snapshot (structured VTK, binary big-endian).
    Returns z (nz), r (nr), th (nt) and the velocity components u_r, u_theta, w as (nz, nr, nt)
    arrays (the repeated theta = 2 pi column is dropped)."""
    with open(fn, "rb") as f:
        b = f.read()
    pos = 0

    def line():
        nonlocal pos
        e = b.index(b"\n", pos)
        s_ = b[pos:e].decode(errors="replace"); pos = e + 1
        return s_
    for _ in range(4):
        line()
    dims = [int(x) for x in line().split()[1:4]]
    npt = int(line().split()[1])
    pts = np.frombuffer(b, ">f4", 3 * npt, pos).reshape(-1, 3); pos += 12 * npt
    vel = None
    while pos < len(b):
        s_ = line().strip()
        if not s_ or s_.startswith("POINT_DATA") or s_.startswith("FIELD"):
            continue
        p = s_.split()
        if p[0] == "SCALARS":
            line(); pos += 4 * npt
        elif p[0] == "VECTORS":
            arr = np.frombuffer(b, ">f4", 3 * npt, pos).reshape(-1, 3); pos += 12 * npt
            if p[1].lower().startswith("vel"):
                vel = arr
        else:
            break
    if vel is None:
        raise ValueError("no velocity in " + fn)
    nx, ny, nz = dims
    P = pts.reshape(nz, ny, nx, 3)[:, :, :-1].astype(np.float64)
    V = vel.reshape(nz, ny, nx, 3)[:, :, :-1].astype(np.float64)
    th = np.arctan2(P[0, 0, :, 1], P[0, 0, :, 0])
    r = np.hypot(P[0, :, 0, 0], P[0, :, 0, 1])
    z = P[:, 0, 0, 2]
    c, s_ = np.cos(th)[None, None, :], np.sin(th)[None, None, :]
    ur = V[..., 0] * c + V[..., 1] * s_
    ut = -V[..., 0] * s_ + V[..., 1] * c
    return z, r, th, ur, ut, V[..., 2]


def m1_phase(w, r, th):
    """Phase (rad) of the m = 1 part of w at each height: the direction the up-flow points to."""
    c = (w * r[None, :, None] * np.exp(1j * th)[None, None, :]).sum(axis=(1, 2))     # w ~ cos(th - psi) -> psi
    return np.angle(c), np.abs(c)


def cell_twist(z, ph, lo, hi):
    """Twist (deg) of one cell: range of the unwrapped phase over its inner 90 %, and its sign
    (+1 if the direction turns anticlockwise going up)."""
    k = (z > lo + 0.05 * (hi - lo)) & (z < hi - 0.05 * (hi - lo))
    u = np.unwrap(ph[k])
    slope = np.polyfit(z[k], u, 1)[0] if k.sum() > 2 else 0.0
    return float(np.degrees(u.max() - u.min())), (1 if slope >= 0 else -1)


def last_snapshot(rd):
    d = os.path.join(rd, "snapshots")
    try:
        sn = sorted(x for x in os.listdir(d) if x.endswith(".vtk"))
    except OSError:
        return None
    return os.path.join(d, sn[-1]) if sn else None


def final_flows(runs, n, a, out, want_fields):
    """Stabilized insulating runs with n cells: twist of each cell (cached) and, if want_fields,
    the aligned, normalized velocity on the common POD grid."""
    sel = [r for r in runs if r["wall"] == "i" and r["n"] == n and stabilized(r) and np.isfinite(r["nu"])]
    cache_fn = os.path.join(out, "twist_cache.csv")
    cache = {}
    if os.path.exists(cache_fn) and not a.no_cache:
        with open(cache_fn, newline="") as f:
            for row in csv.DictReader(f):
                cache[row["run"]] = row
    nzc = a.pod_nz
    zt = np.concatenate([c + (np.arange(nzc) + 0.5) / nzc for c in range(n)])     # common z grid
    res, t0, nread = [], time.time(), 0
    r_ref, n_rint = None, 0
    for k, r in enumerate(sel):
        rd = os.path.join(a.runs_dir, r["name"])
        sn = last_snapshot(rd)
        if sn is None:
            continue
        key = stamp(sn)
        c = cache.get(r["name"])
        if c and c["key"] == key and not want_fields:
            r2 = dict(r, twist=[float(x) for x in c["twist"].split(";")], snapshot=os.path.basename(sn))
            res.append(r2)
            continue
        try:
            z, rr, th, ur, ut, w = read_vtk(sn)
        except (OSError, ValueError) as e:
            print("  %s: cannot read %s (%s)" % (r["name"], sn, e)); continue
        nread += 1
        if nread % 100 == 0:
            print("  ... %d snapshots read (%.0f s)" % (nread, time.time() - t0), flush=True)
        ph, amp = m1_phase(w, rr, th)
        tw = [cell_twist(z, ph, c_, c_ + 1)[0] for c_ in range(n)]
        cache[r["name"]] = {"run": r["name"], "key": key, "twist": ";".join("%.3f" % x for x in tw)}
        r2 = dict(r, twist=tw, snapshot=os.path.basename(sn))
        if want_fields:
            # 1. interpolate in z to the common grid (linear)
            j = np.clip(np.searchsorted(z, zt), 1, len(z) - 1)
            f = np.clip((zt - z[j - 1]) / (z[j] - z[j - 1]), 0.0, 1.0)[:, None, None]
            U = [(1 - f) * q[j - 1] + f * q[j] for q in (ur, ut, w)]
            # ... and in r to the radial grid of the first run (runs with another r_cluster)
            if r_ref is None:
                r_ref = rr.copy()
            elif len(rr) != len(r_ref) or not np.allclose(rr, r_ref, rtol=1e-4):
                jr = np.clip(np.searchsorted(rr, r_ref), 1, len(rr) - 1)
                fr = np.clip((r_ref - rr[jr - 1]) / (rr[jr] - rr[jr - 1]), 0.0, 1.0)[None, :, None]
                U = [(1 - fr) * q[:, jr - 1] + fr * q[:, jr] for q in U]
                n_rint += 1
            rr = r_ref
            # 2. rotate: the up-flow points to theta = 0 at the middle of the bottom cell
            kmid = int(np.argmin(abs(zt - 0.5)))
            phw, _ = m1_phase(U[2], rr, th)
            phi0 = phw[kmid]
            m = np.fft.fftfreq(len(th)) * len(th)
            shift = np.exp(1j * m * phi0)
            U = [np.fft.ifft(np.fft.fft(q, axis=2) * shift[None, None, :], axis=2).real for q in U]
            # 3. mirror so that the bottom cell twists anticlockwise going up
            ph2, _ = m1_phase(U[2], rr, th)
            if cell_twist(zt, ph2, 0.0, 1.0)[1] < 0:
                U = [U[0][..., ::-1], -U[1][..., ::-1], U[2][..., ::-1]]
            r2["U"] = np.stack(U).astype(np.float32)          # (3, nz, nr, nt)
            r2["grid"] = (zt, rr, th)
        res.append(r2)
    with open(cache_fn, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["run", "key", "twist"])
        wr.writeheader()
        for v in cache.values():
            wr.writerow({k_: v[k_] for k_ in ("run", "key", "twist")})
    print("n = %d: %d stabilized insulating runs (%d snapshots read%s)" % (n, len(res), nread,
          ", %d interpolated to the common radial grid" % n_rint if n_rint else ""))
    return res


def ra_colours(ras):
    """Ra as colour: the Ra range split into up to 8 equal bins, coloured with the Okabe-Ito colours
    from blue (low Ra) to black (high Ra): (colormap, norm, bin edges)."""
    from matplotlib.colors import ListedColormap, BoundaryNorm
    K = max(1, min(8, len(set(ras))))
    edges = np.linspace(min(ras), max(ras), K + 1)
    if edges[0] == edges[-1]:
        edges = np.array([edges[0] * 0.999, edges[0] * 1.001])
        K = 1
    cmap = ListedColormap(OI_ORDERED[:K])
    return cmap, BoundaryNorm(edges, K), edges


def fig3(runs, a, out, flows):
    for n in (1, 2):
        rs = flows.get(n) or final_flows(runs, n, a, out, False)
        if not rs:
            continue
        cmap, norm, edges = ra_colours([r["Ra"] for r in rs])
        fig, ax = plt.subplots(figsize=a.size)
        marks = ["o", "^"]
        for c in range(n):
            ax.scatter([r["twist"][c] for r in rs], [r["nu"] for r in rs], c=[r["Ra"] for r in rs], cmap=cmap,
                       norm=norm, s=a.ms ** 2 * 1.6, marker=marks[c], edgecolors="none", linewidths=0, zorder=3)
            if n > 1:
                ax.scatter([], [], marker=marks[c], s=40, color="0.6", edgecolors="none", linewidths=0,
                           label="bottom cell" if c == 0 else "top cell")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, pad=0.02, ticks=edges)
        cb.ax.set_yticklabels(["%.3g" % e for e in edges])
        cb.set_label("Ra (whole container), in %d bins" % (len(edges) - 1))
        style(ax, a)
        ax.set_xlabel("twist of the m = 1 circulation from the bottom to the top of the cell (degrees)")
        ax.set_ylabel(nu_label(a))
        ax.set_title("Nu vs twist, n = %d, insulating sidewall: %d stabilized runs, last snapshot%s"
                     % (n, len(rs), "" if n == 1 else "\n(one point per cell: circles = bottom cell, "
                        "triangles = top cell; Nu is the run's)"))
        if n > 1:
            ax.legend(loc="best", frameon=False)
        base = os.path.join(sub_dir(out, "fig3_twist"), "fig3_twist_n%d_insulating" % n)
        save(fig, base + ".png", a.dpi)
        with open(base + ".csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "Ra", "Nu", "snapshot"] + ["twist_cell%d_deg" % (c + 1) for c in range(n)])
            for r in rs:
                w.writerow([r["name"], "%g" % r["Ra"], "%.6g" % r["nu"], r["snapshot"]] + ["%.2f" % t for t in r["twist"]])
        print("wrote", base + ".csv")


def fig5(runs, a, out, n, rs):
    from matplotlib.colors import TwoSlopeNorm
    if rs:
        zt, rr, th = rs[0]["grid"]
        nr, nt = len(rr), len(th)
        if any(r["U"].shape != rs[0]["U"].shape or not np.allclose(r["grid"][1], rr, rtol=1e-4) for r in rs):
            print("figure 5, n = %d: the runs have different radial/azimuthal grids; POD skipped" % n); return
        # volume weights r dr dtheta dz
        e = np.r_[0.0, 0.5 * (rr[1:] + rr[:-1]), rr[-1] + 0.5 * (rr[-1] - rr[-2])]
        vol = (rr * np.diff(e))[None, :, None] * (2 * np.pi / nt) * (1.0 / a.pod_nz) * np.ones((len(zt), nr, nt))
        sw = np.sqrt(np.concatenate([vol.ravel()] * 3)).astype(np.float32)
        X = np.empty((len(rs), sw.size), dtype=np.float32)
        for i, r in enumerate(rs):
            x = r.pop("U").ravel() * sw                            # free each run's field once copied
            X[i] = x / max(float(np.linalg.norm(x)), 1e-30)      # same kinetic energy for every run
        mean = X.mean(axis=0)
        X -= mean
        Xc = X
        G = (Xc @ Xc.T).astype(np.float64)                        # float32 product: no big copies
        lam, V = np.linalg.eigh(G)
        lam, V = lam[::-1].clip(min=0), V[:, ::-1]
        frac = lam / lam.sum()
        K = min(a.pod_modes, len(rs) - 1)
        modes, amps = [], []
        nu = np.array([r["nu"] for r in rs])
        for k in range(K):
            a_k = V[:, k] * np.sqrt(lam[k])
            phi = (Xc.T @ V[:, k].astype(np.float32)) / np.sqrt(lam[k])
            if np.corrcoef(a_k, nu)[0, 1] < 0:                    # sign: amplitude grows with Nu
                a_k, phi = -a_k, -phi
            amps.append(a_k)
            modes.append((phi / sw).reshape(3, len(zt), nr, nt))
        meanf = (mean / sw).reshape(3, len(zt), nr, nt)
        tag = "n%d_insulating" % n
        # (a) energy of the modes
        fig, ax = plt.subplots(figsize=(9, 4.5))
        M = min(20, len(frac))
        ax.bar(np.arange(1, M + 1), 100 * frac[:M], color=OKABE_ITO[0], edgecolor="white", lw=0.5)
        ax2 = ax.twinx()
        ax2.plot(np.arange(1, M + 1), 100 * np.cumsum(frac[:M]), "o-", color=OKABE_ITO[1], ms=3, lw=1)
        ax2.set_ylim(0, 102); ax2.set_ylabel("cumulative (%)")
        ax.set_xlabel("mode"); ax.set_ylabel("share of the run-to-run differences (%)")
        ax.set_xticks(np.arange(1, M + 1))
        ax.set_title("POD across %d stabilized runs, n = %d, insulating: energy of each mode" % (len(rs), n))
        save(fig, os.path.join(sub_dir(out, "fig5_pod"), "fig5_pod_%s_energy.png" % tag), a.dpi)
        # (b) the average flow and the leading modes
        rows = [("average flow", meanf)] + [("mode %d  (%.1f %%)" % (k + 1, 100 * frac[k]), modes[k]) for k in range(K)]
        fig = plt.figure(figsize=(13, 2.1 * len(rows) + 0.6))
        gs = fig.add_gridspec(len(rows), 2, width_ratios=[5.2, 1], hspace=0.45, wspace=0.08)
        j0 = [0, nt - 1]                                   # theta just either side of 0
        j1 = [nt // 2 - 1, nt // 2]                        # ... and of pi
        kmid = int(np.argmin(abs(zt - 0.5)))
        for i, (title, F) in enumerate(rows):
            wv = F[2]
            sec = np.concatenate([wv[:, ::-1, j1].mean(axis=2), wv[:, :, j0].mean(axis=2)], axis=1)  # x from -R to R
            xs = np.concatenate([-rr[::-1], rr])
            lim = float(np.abs(wv).max()) or 1.0
            nrm = TwoSlopeNorm(0.0, -lim, lim)
            ax = fig.add_subplot(gs[i, 0])
            ax.pcolormesh(zt, xs, sec.T, cmap=oi_diverging(), norm=nrm, shading="nearest", rasterized=True)
            for c_ in range(1, n):
                ax.axvline(c_, color="0.2", lw=1.2)
            ax.axvline(0.5, color="0.4", lw=0.6, ls=":")
            ax.set_ylabel("x", fontsize=8); ax.tick_params(labelsize=7)
            ax.set_xlim(0, n)
            ax.set_title(title + ": vertical velocity w in the vertical section through the axis "
                         "(height along x, width stretched)", fontsize=9, loc="left")
            if i == len(rows) - 1:
                ax.set_xlabel("height z (cell heights; bottom plate at 0)")
            axd = fig.add_subplot(gs[i, 1])
            T_, R_ = np.meshgrid(np.r_[th, th[0] + 2 * np.pi], rr)
            W_ = np.concatenate([wv[kmid], wv[kmid][:, :1]], axis=1)
            axd.pcolormesh(R_ * np.cos(T_), R_ * np.sin(T_), W_, cmap=oi_diverging(), norm=nrm, shading="gouraud",
                           rasterized=True)
            ur_, ut_ = F[0][kmid], F[1][kmid]
            rsel = slice(2, nr, 3)
            TT, RR = np.meshgrid(th[::2], rr[rsel])
            ux = ur_[rsel, ::2] * np.cos(TT) - ut_[rsel, ::2] * np.sin(TT)
            uy = ur_[rsel, ::2] * np.sin(TT) + ut_[rsel, ::2] * np.cos(TT)
            axd.quiver(RR * np.cos(TT), RR * np.sin(TT), ux, uy, color="0.15", width=0.012)
            phs = np.linspace(0, 2 * np.pi, 121)
            axd.plot(rr[-1] * np.cos(phs), rr[-1] * np.sin(phs), color="0.3", lw=0.8)
            axd.set_aspect("equal"); axd.set_axis_off()
            axd.set_title("horizontal section at z = 0.5 (dotted)", fontsize=8)
        fig.suptitle("POD across %d stabilized runs, n = %d, insulating: average final flow and the leading modes "
                     "(orange = up, blue = down;\neach run rotated to the same direction, mirrored to the same twist "
                     "and scaled to the same energy before the POD)" % (len(rs), n), fontsize=10)
        save(fig, os.path.join(sub_dir(out, "fig5_pod"), "fig5_pod_%s_modes.png" % tag), a.dpi)
        # (c) amplitude of each mode against Nu
        cmap, norm, edges = ra_colours([r["Ra"] for r in rs])
        cols = 2 if K > 1 else 1
        rows_n = int(math.ceil(K / cols))
        fig, axs = plt.subplots(rows_n, cols, figsize=(11, 4.4 * rows_n), squeeze=False)
        fig.subplots_adjust(hspace=0.42, wspace=0.25)
        for k in range(K):
            ax = axs[k // cols][k % cols]
            ax.scatter(amps[k], nu, c=[r["Ra"] for r in rs], cmap=cmap, norm=norm, s=a.ms ** 2 * 1.4,
                       edgecolors="none", linewidths=0)
            style(ax, a)
            ax.set_xlabel("amplitude of mode %d" % (k + 1)); ax.set_ylabel("Nu")
            ax.set_title("mode %d (%.1f %%): correlation with Nu %.2f" % (k + 1, 100 * frac[k], np.corrcoef(amps[k], nu)[0, 1]),
                         fontsize=10)
        for k in range(K, rows_n * cols):
            axs[k // cols][k % cols].set_axis_off()
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=axs, pad=0.02, shrink=0.8, ticks=edges)
        cb.ax.set_yticklabels(["%.3g" % e for e in edges])
        cb.set_label("Ra (whole container), in %d bins" % (len(edges) - 1))
        fig.suptitle("POD across %d stabilized runs, n = %d, insulating: each run's amount of each mode vs its Nu"
                     % (len(rs), n), fontsize=11)
        save(fig, os.path.join(sub_dir(out, "fig5_pod"), "fig5_pod_%s_amplitudes.png" % tag), a.dpi)
        with open(os.path.join(sub_dir(out, "fig5_pod"), "fig5_pod_%s_amplitudes.csv" % tag), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "Ra", "Nu"] + ["twist_cell%d_deg" % (c + 1) for c in range(n)] +
                       ["mode%d" % (k + 1) for k in range(K)])
            for i, r in enumerate(rs):
                w.writerow([r["name"], "%g" % r["Ra"], "%.6g" % r["nu"]] + ["%.2f" % t for t in r["twist"]] +
                           ["%.5g" % amps[k][i] for k in range(K)])
        print("wrote", os.path.join(sub_dir(out, "fig5_pod"), "fig5_pod_%s_amplitudes.csv" % tag))


# ---------------------------------------------------------------------------------------------
def grid_of(rd):
    return PGR.build_grid(PGR.read_params(PGR.find_params(rd)))


VIEWS = {"top": (90.0, -90.0), "side": (0.0, -90.0), "angled": (24.0, -60.0)}   # (elevation, azimuth) deg


def projector(view):
    el, az = (math.radians(v) for v in VIEWS[view])
    toward = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])

    def proj(x, y, z):
        u = -np.asarray(x) * math.sin(az) + np.asarray(y) * math.cos(az)
        v = np.asarray(z) * math.cos(el) - (np.asarray(x) * math.cos(az) + np.asarray(y) * math.sin(az)) * math.sin(el)
        return u, v
    return proj, toward


def draw_grid(ax, g, view, a):
    """The grid of one container (scaled to total height 1) in an orthographic view drawn in 2D.
    Only the near side of the cylinder is drawn; returns k (every k-th horizontal line drawn)."""
    H = g["Ztop"]
    R = g["R"] / H * a.stretch
    zf = np.asarray(g["zf"]) / H
    walls = [w / H for w in g["walls"]]
    cells = [(z0 / H, z1 / H) for z0, z1, _ in g["cells"]]
    th = np.asarray(g["th"])
    rf = np.asarray(g["rf"]) / g["R"] * R
    phi = np.linspace(0, 2 * np.pi, 241)
    k = max(1, int(math.ceil(len(zf) / a.max_rings)))
    rings = sorted(set(list(zf[::k])) - set(walls))
    HOT, COLD, IFACE, LINE = OKABE_ITO[1], OKABE_ITO[0], "#000000", "0.35"
    ax.set_aspect("equal")
    ax.set_axis_off()
    if view == "top":
        for t in th:
            ax.plot([0, R * np.cos(t)], [0, R * np.sin(t)], color=LINE, lw=0.6)
        for r in rf[1:-1]:
            ax.plot(r * np.cos(phi), r * np.sin(phi), color=LINE, lw=0.6)
        ax.fill(R * np.cos(phi), R * np.sin(phi), color=COLD, alpha=0.07, lw=0)
        ax.plot(R * np.cos(phi), R * np.sin(phi), color=COLD, lw=1.8)
        ax.set_xlim(-1.05 * R, 1.05 * R); ax.set_ylim(-1.05 * R, 1.05 * R)
        return k
    proj, tw = projector(view)
    nx, ny = np.cos(phi), np.sin(phi)
    front = nx * tw[0] + ny * tw[1] > 1e-9                  # sidewall points that face the viewer
    # the near arc as one ordered piece (start right after the far side)
    idx = np.arange(len(phi))
    start = int(np.argmax(~front[:-1] & front[1:])) + 1 if (~front).any() else 0
    order = np.roll(idx[:-1], -start)
    farc = order[front[order]]

    def arc(z, which):
        sel = farc if which == "front" else order[~front[order]]
        return proj(R * nx[sel], R * ny[sel], np.full(len(sel), z))

    # cell walls: the visible band between the near arcs of the bottom and top of each cell
    for c, (z0, z1) in enumerate(cells):
        u0, v0 = arc(z0, "front")
        u1, v1 = arc(z1, "front")
        ax.fill(np.r_[u0, u1[::-1]], np.r_[v0, v1[::-1]], color=CELL[c % len(CELL)], alpha=0.30, lw=0)
    # vertical grid lines on the near side
    for t in th:
        if math.cos(t) * tw[0] + math.sin(t) * tw[1] > 1e-9:
            u, v = proj([R * math.cos(t)] * 2, [R * math.sin(t)] * 2, [0.0, 1.0])
            ax.plot(u, v, color=LINE, lw=0.3)
    # horizontal grid lines (near arcs)
    for z in rings:
        u, v = arc(z, "front")
        ax.plot(u, v, color=LINE, lw=0.3)
    # the top plate is seen from above in the angled view: its r-theta mesh
    if VIEWS[view][0] > 0:
        uu, vv = proj(R * nx, R * ny, np.ones_like(phi))
        ax.fill(uu, vv, color=COLD, alpha=0.18, lw=0)
        for t in th:
            u, v = proj([0, R * math.cos(t)], [0, R * math.sin(t)], [1.0, 1.0])
            ax.plot(u, v, color=LINE, lw=0.3)
        for r in rf[1:-1]:
            u, v = proj(r * nx, r * ny, np.ones_like(phi))
            ax.plot(u, v, color=LINE, lw=0.3)
    # plates and interfaces
    for z in walls:
        col, lw = (HOT, 1.8) if z < 1e-9 else (COLD, 1.8) if z > 1 - 1e-9 else (IFACE, 1.3)
        u, v = arc(z, "front")
        ax.plot(u, v, color=col, lw=lw, solid_capstyle="round")
        if VIEWS[view][0] > 0 and z > 1e-9:                 # far half visible from above (through the fluid)
            u, v = arc(z, "back")
            ax.plot(u, v, color=col, lw=0.8 if z < 1 - 1e-9 else lw, alpha=0.5 if z < 1 - 1e-9 else 1.0)
    # outline
    for sgn in (-1, 1):
        t = math.atan2(tw[1], tw[0]) + sgn * math.pi / 2
        u, v = proj([R * math.cos(t)] * 2, [R * math.sin(t)] * 2, [0.0, 1.0])
        ax.plot(u, v, color="0.25", lw=0.7)
    return k


def fig6(runs, a, out):
    sel = {}
    for r in runs:
        if r["wall"] == a.grid_wall and abs(r["Ra"] / a.grid_ra - 1) < 1e-9:
            if r["n"] not in sel or r["trial"] < sel[r["n"]]["trial"]:
                sel[r["n"]] = r
    if not sel:
        print("figure 6: no %s runs with Ra = %g" % (WALL[a.grid_wall], a.grid_ra)); return
    grids = {}
    for n in sorted(sel):
        try:
            grids[n] = grid_of(os.path.join(a.runs_dir, sel[n]["name"]))
        except SystemExit as e:
            print("figure 6: n = %d: %s" % (n, e))
    note = "" if a.stretch == 1 else "; radius drawn %g x larger" % a.stretch
    for n, g in grids.items():
        fig = plt.figure(figsize=(11, 10))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 0.75, 0.9], wspace=0.05)
        k = 1
        for i, view in enumerate(("top", "side", "angled")):
            ax = fig.add_subplot(gs[0, i])
            k = draw_grid(ax, g, view, a)
            ax.set_title({"top": "from above", "side": "from the side", "angled": "angled, from the top"}[view],
                         fontsize=11)
        fig.suptitle("Grid of %s: n = %d cell%s, %d x %d x %d (azimuthal x radial x vertical)\n"
                     "vermillion = hot plate, blue = cold plate, black rings = interfaces; %s%s"
                     % (sel[n]["name"], n, "" if n == 1 else "s", g["Nt"], g["Nr"], g["Nz"],
                        "every horizontal grid line drawn" if k == 1 else "every %s horizontal grid line drawn"
                        % ordinal(k), note), fontsize=11)
        save(fig, os.path.join(sub_dir(out, "fig6_grid"), "fig6_grid_n%02d.png" % n), a.dpi)
    for view in ("side", "angled"):
        ns = sorted(grids)
        fig, axs = plt.subplots(1, len(ns), figsize=(14, 10))
        axs = np.atleast_1d(axs)
        for ax, n in zip(axs, ns):
            draw_grid(ax, grids[n], view, a)
            ax.set_title("n = %d" % n, fontsize=12)
        fig.suptitle("Grids at Ra = %g (%s sidewall), %s view: one container divided into n cells%s"
                     % (a.grid_ra, WALL[a.grid_wall], "side" if view == "side" else "angled", note), fontsize=12)
        fig.subplots_adjust(wspace=0.0, left=0.01, right=0.99, top=0.92, bottom=0.02)
        save(fig, os.path.join(sub_dir(out, "fig6_grid"), "fig6_grid_all_%s.png" % view), a.dpi)


def ordinal(k):
    return "%d%s" % (k, "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th"))


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Summary figures", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("runs_dir", nargs="?", default=PNS.default_runs_dir())
    ap.add_argument("--fig", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6], choices=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--out-dir")
    ap.add_argument("--nu", choices=["hot", "cold", "vol", "plates"], default="hot")
    ap.add_argument("--avg-frac", type=float, default=0.2)
    ap.add_argument("--size", type=float, nargs=2, default=[10.0, 6.5])
    ap.add_argument("--ms", type=float, default=4.0)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--logx", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--min-n", type=int, default=6)
    ap.add_argument("--states-n", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--state-gap", type=float, default=0.03)
    ap.add_argument("--state-spread", type=float, default=0.015)
    ap.add_argument("--min-trials", type=int, default=3)
    ap.add_argument("--pod-nz", type=int, default=128)
    ap.add_argument("--pod-modes", type=int, default=4)
    ap.add_argument("--grid-ra", type=float, default=3e8)
    ap.add_argument("--grid-wall", choices=["i", "c"], default="i")
    ap.add_argument("--stretch", type=float, default=1.0)
    ap.add_argument("--max-rings", type=int, default=160)
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    if not os.path.isdir(a.runs_dir):
        sys.exit("no folder " + a.runs_dir)
    a.size = tuple(a.size)
    out = a.out_dir or os.path.join(PNS.top_dir(a.runs_dir), "figures")
    os.makedirs(out, exist_ok=True)
    print("runs: %s\nfigures: %s" % (os.path.realpath(a.runs_dir), os.path.realpath(out)))
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    runs = collect_runs(a.runs_dir, a.nu, a.avg_frac, os.path.join(out, "nu_cache.csv"), not a.no_cache)
    with open(os.path.join(out, "runs_nu.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "aspect", "Ra_total", "n", "trial", "sidewall", "Nu", "Nu_err", "t_end", "status"])
        for r in runs:
            w.writerow([r["name"], r["asp"], "%g" % r["Ra"], r["n"], r["trial"], WALL[r["wall"]],
                        "%.6g" % r["nu"], "%.3g" % r["err"], "%.6g" % r["t_end"], r["reason"]])
    if 1 in a.fig:
        fig1(runs, a, out)
    if 2 in a.fig:
        fig2(runs, a, out)
    flows = {}
    if 5 in a.fig:                    # one n at a time: the velocity fields take a lot of memory
        for n in (1, 2):
            rs = final_flows(runs, n, a, out, True)
            fig5(runs, a, out, n, rs)
            for r in rs:
                r.pop("U", None)
            flows[n] = rs
    if 3 in a.fig:
        fig3(runs, a, out, flows)
    if 4 in a.fig:
        fig4(runs, a, out)
    if 6 in a.fig:
        fig6(runs, a, out)


if __name__ == "__main__":
    main()
