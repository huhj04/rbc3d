#!/usr/bin/env python3
"""Find runs whose files were not written properly (for example because the disk quota was
full) and resubmit them.  Run on Discovery, from rbc/.  Before a run is resubmitted, run_dir in its
input is set to the absolute path of its folder, so the job writes there (runs moved from home1 to
scratch1 keep working).

For every run directory  runs/Asp.../  that has no job queued or running under its name, the
script checks
  STATUS               present and complete (reason, time); missing = the job ended without
                       finishing (killed, crashed, or the disk was full)
  timeseries/*.dat     nusselt.dat, ra_eff.dat, cells.dat: every line complete (same number of
                       columns, numbers only, last line ends with a newline), and no time gap
                       in nusselt.dat larger than 3 output intervals (rows lost while the disk
                       was full); the last time equals the STATUS time
  checkpoints/latest   present, meta.txt readable, stab.bin of the right length
  output files         no empty files; snapshots/*.vtk all the same size (within the few
                       bytes of the header); text files in slices/ and profiles/ not more
                       than 1 % shorter than the others of their kind
  run.log, slurm_*.out "checkpoint ... could NOT be written", "Disk quota exceeded" and
                       "No space left on device" messages (reported, not errors by themselves)

Each damaged run gets one of two remedies:
  continue   everything up to the last good checkpoint is fine: the three .dat files are cut
             back to the checkpoint time (rows after it, and any broken last line, are
             removed), STATUS is renamed STATUS.old, and the run is resubmitted; with
             restart = auto it continues from the checkpoint and rewrites what was lost
  rerun      damage before the last checkpoint (lost rows, broken lines), or no usable
             checkpoint: the directory is renamed  runs/bad_<NAME>_<date>  (kept, not
             deleted; no script reads bad_* folders) and the run starts again from t = 0 in
             a fresh  runs/<NAME>/  with the same input file (same seed)
Damaged snapshot/slice/profile files written BEFORE the last checkpoint cannot be redone by
"continue"; they are reported, and --rerun-damaged-outputs sends such runs to "rerun".

--queued checks the runs whose jobs are WAITING in the queue (PENDING), before they start; see
below.  Running jobs are never checked (their files are being written).

Usage (on Discovery, from rbc/):
  python3 scripts/check_runs.py                    # report only
  python3 scripts/check_runs.py --queued           # check the pending jobs' runs (report only)
  python3 scripts/check_runs.py --fix              # repair + resubmit the "continue" runs (asks once)
  python3 scripts/check_runs.py --fix --rerun      # also restart the "rerun" runs from scratch
  python3 scripts/check_runs.py --only 'Asp005_Ra3e8_i_n1*' --fix
Options:
  runs_dir                 default /scratch1/$USER/rbc3d/runs if that folder exists, else runs
                           (the environment variable RBC_RUNS overrides both)
  --only PATTERN [..]      only run names matching these shell patterns (quote them)
  --fix                    act on the "continue" runs
  --rerun                  with --fix: act on the "rerun" runs too
  --rerun-damaged-outputs  count damaged output files before the checkpoint as "rerun"
  --wall-time              also resubmit healthy runs that stopped at the wall time
  --slurm FILE             job script (default scripts/submit.slurm)
  --sbatch-args="..."      extra sbatch options, written with the = sign
  --yes                    do not ask before acting
  --verbose                list every problem of every run (default: a summary line each)
  --queued                 check the runs of PENDING jobs instead (report only, changes nothing):
                           input (restart = auto, run_dir = this folder, t_end beyond the checkpoint),
                           checkpoints/latest complete (meta.txt, stab.bin length, fields.bin size
                           for the grid in meta.txt), time series intact and ending at the checkpoint
                           time (rows after it would be repeated, rows missing before it are lost),
                           no unfinished push_runs.py copy, and no second job with the same name.
                           A run with data but no usable checkpoint would start again from t = 0.
  --queued --fix           repair the pending runs whose time series do not end at their checkpoint
                           (the job is held, fixed, released): rows after the checkpoint are cut;
                           missing rows before it are copied from --fill-from DIR (the same run in an
                           older copy, e.g. the home1 runs2 folder, only if its history matches),
                           otherwise the run restarts from the newest earlier complete checkpoint and
                           its time series are cut back to that time (a few time units recomputed)
Before resubmitting, make sure there is free space (check with: myquota), or the runs fail again.
Actions are logged in resubmitted_runs.csv in the folder that holds runs/ (rbc3d/).  Works with Python 3.6, no extra modules.
"""
import argparse, collections, csv, fnmatch, os, re, shlex, statistics, struct, subprocess, sys, time


def default_runs_dir():
    """The runs folder: $RBC_RUNS if set; else /scratch1/<user>/rbc3d/runs if that folder exists
    (runs live on scratch1, which has a 10 TB quota, instead of the 100 GB home1); else runs."""
    env = os.environ.get("RBC_RUNS")
    if env:
        return env
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    s = os.path.join("/scratch1", user, "rbc3d", "runs")
    return s if user and os.path.isdir(s) else "runs"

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


def set_key(text, key, value):
    """Replace 'key = old   # comment' by 'key = value   # comment'; append the key if missing."""
    pat = re.compile(r"^(\s*" + re.escape(key) + r"\s*=\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
    if pat.search(text):
        return pat.sub(lambda m: m.group(1) + str(value) + m.group(3), text, count=1)
    return text.rstrip("\n") + "\n%s = %s\n" % (key, value)

NAME = re.compile(r"^Asp[0-9A-Za-z._+-]+$")
TAG_T = re.compile(r"_t(\d+\.\d+)\.dat$")
QUOTA_MSG = re.compile(r"Disk quota exceeded|No space left on device", re.I)


def read_keys(fn):
    out = {}
    try:
        with open(fn, errors="replace") as f:
            for line in f:
                p = line.split("#")[0]
                if "=" in p:
                    k, v = p.split("=", 1)
                    out.setdefault(k.strip(), v.strip())
    except OSError:
        pass
    return out


def scan_series(fn, every=None):
    """Parse a time series.  Returns dict: rows (list of (t, dt or None, line index)), ncol, bad
    (list of 1-based line numbers of damaged lines), partial_end (bool), gaps (list of (t0, t1)),
    lines (the raw lines, for trimming)."""
    try:
        with open(fn, "rb") as f:
            data = f.read()
    except OSError:
        return None
    res = {"rows": [], "ncol": 0, "bad": [], "partial_end": bool(data) and not data.endswith(b"\n"), "gaps": []}
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    res["lines"] = lines
    counts = {}
    nf = []
    for line in lines:
        n = 0 if (not line or line[:1] == b"#") else len(line.split())
        nf.append(n)
        if n:
            counts[n] = counts.get(n, 0) + 1
    ncol = max(counts, key=counts.get) if counts else 0
    res["ncol"] = ncol
    last = len(lines) - 1
    use_dt = bool(every) and ncol >= 6
    prev_t = prev_dt = None
    for i, line in enumerate(lines):
        if nf[i] == 0:
            if line.strip() and line[:1] != b"#":
                res["bad"].append(i + 1)
            continue
        if nf[i] != ncol or (res["partial_end"] and i == last):
            res["bad"].append(i + 1)
            continue
        p = line.split()
        try:
            t = float(p[0])
            dt = float(p[5]) if use_dt else None
            if use_dt or i == last or i % 997 == 0:     # spot-check that the other columns are numbers
                [float(x) for x in p]
        except ValueError:
            res["bad"].append(i + 1)
            continue
        res["rows"].append((t, dt, i))
        if use_dt and prev_t is not None and t > prev_t:
            if t - prev_t > 3 * every * max(dt, prev_dt) + 1e-6:
                res["gaps"].append((prev_t, t))
        prev_t, prev_dt = t, dt
    return res


def stab_ok(fn):
    try:
        size = os.path.getsize(fn)
        with open(fn, "rb") as f:
            n = struct.unpack("i", f.read(4))[0]
        return n >= 0 and size == 4 + 24 * n
    except (OSError, struct.error):
        return False


def vtk_time(fn):
    try:
        with open(fn, "rb") as f:
            f.readline()
            m = re.search(rb"t=([0-9.eE+-]+)", f.readline())
        return float(m.group(1)) if m else None
    except (OSError, ValueError):
        return None


def check_outputs(rd):
    """Damaged output files: list of (path relative to run dir, time or None)."""
    bad = []
    for sub, ext in (("snapshots", ".vtk"), ("slices", ".dat"), ("profiles", ".dat")):
        d = os.path.join(rd, sub)
        if not os.path.isdir(d):
            continue
        sizes = {}
        for e in os.scandir(d):
            if e.name.endswith(ext) and e.is_file():
                sizes[e.name] = e.stat().st_size
        files = list(sizes)
        if not sizes:
            continue
        if ext == ".vtk":
            common = collections.Counter(sizes.values()).most_common(1)[0][0]
        groups = {}
        for x in files:                                   # Tz_*.dat and xz_*.dat sized separately
            groups.setdefault(x.split("_")[0], []).append(sizes[x])
        for x in files:
            p = os.path.join(d, x); s = sizes[x]; broken = s == 0
            if ext == ".vtk":
                broken = broken or abs(s - common) > 200      # the header (time) varies by a few bytes
                t = vtk_time(p) if not broken or s > 200 else None
            else:
                # fixed-format text: all files of one kind are the same size to within ~0.01 %;
                # a file cut short by a full disk is smaller (sizes only, no file is opened)
                med = statistics.median(groups[x.split("_")[0]])
                broken = broken or s < 0.99 * med
                m = TAG_T.search(x)
                t = float(m.group(1)) if m else None
            if broken:
                bad.append((os.path.join(sub, x), t))
    return bad


def check_pending(rd, name, njobs):
    """Problems (list), notes (list) and fix for a run whose job is waiting in the queue.
    fix is ("after"|"before", t_last, tc) when the ONLY problem is that nusselt.dat does not end at
    the checkpoint time (repairable with --queued --fix), else None."""
    problems, notes = [], []
    fix = None
    if njobs > 1:
        problems.append("%d jobs with this name in the queue: they would write the same folder" % njobs)
    if not os.path.isdir(rd):
        return problems + ["no run folder"], notes, None
    inp_fn = os.path.join(rd, name + ".in")
    if not os.path.isfile(inp_fn):
        return problems + ["no input file %s.in: the job will fail at once" % name], notes, None
    if os.path.exists(os.path.join(rd, ".push_partial")):
        problems.append("push_runs.py has not finished copying this run (.push_partial)")
    inp = read_keys(inp_fn)
    if inp.get("restart", "auto") != "auto":
        problems.append("restart = %s (not auto): it will not continue from its checkpoint" % inp.get("restart"))
    rdir = inp.get("run_dir", "")
    if rdir and os.path.isabs(rdir) and os.path.realpath(rdir) != os.path.realpath(rd):
        problems.append("run_dir = %s is not this folder: the job writes somewhere else" % rdir)
    elif rdir and not os.path.isabs(rdir):
        notes.append("run_dir = %s is relative (fine if the job is submitted from rbc/)" % rdir)
    try:
        t_end = float(inp.get("t_end", "nan"))
    except ValueError:
        t_end = float("nan")
    every = int(float(inp.get("timeseries_every", "10")))
    if os.path.exists(os.path.join(rd, "STATUS")):
        notes.append("STATUS present while queued (extend/check scripts could submit it once more)")
    ckdir = os.path.join(rd, "checkpoints")
    have_ck = os.path.isdir(ckdir) and any(x.startswith("ckpt_") for x in os.listdir(ckdir))
    have_ts = os.path.isdir(os.path.join(rd, "timeseries"))
    if not have_ck and not have_ts:
        notes.append("new run (starts at t = 0)")
        return problems, notes, None
    # the checkpoint it will start from
    ck = os.path.join(ckdir, "latest")
    tc = None
    if not os.path.isdir(ck):
        problems.append("checkpoints/latest missing: it would start again from t = 0")
    else:
        meta = read_keys(os.path.join(ck, "meta.txt"))
        try:
            tc = float(meta["time"])
            nt, nr, nz = (int(meta[k]) for k in ("Nt_total", "Nr_total", "Nz_total"))
        except (KeyError, ValueError):
            problems.append("checkpoints/latest/meta.txt unreadable")
            nt = None
        if not stab_ok(os.path.join(ck, "stab.bin")):
            problems.append("checkpoints/latest/stab.bin missing or the wrong length")
        fb = os.path.join(ck, "fields.bin")
        if not os.path.isfile(fb):
            problems.append("checkpoints/latest/fields.bin missing")
        elif nt is not None:
            want = 40 * (nt + 2) * (nr + 2) * (nz + 2)            # 5 fields of doubles, with ghost layers
            if os.path.getsize(fb) != want:
                problems.append("checkpoints/latest/fields.bin is %d bytes, %d expected for the grid %dx%dx%d"
                                % (os.path.getsize(fb), want, nt, nr, nz))
            try:
                g = (int(inp.get("Nt", nt)), int(inp.get("Nr", nr)))
                if g != (nt, nr):
                    notes.append("input grid differs from the checkpoint's: the fields will be interpolated")
            except ValueError:
                pass
        if tc is not None and t_end == t_end and t_end <= tc:
            problems.append("t_end = %g is not beyond the checkpoint time %.6g: it would stop at once" % (t_end, tc))
    # time series must end where the checkpoint is
    for fn in ("nusselt.dat", "ra_eff.dat", "cells.dat"):
        sc = scan_series(os.path.join(rd, "timeseries", fn), every if fn == "nusselt.dat" else None)
        if sc is None or not sc["rows"]:
            problems.append("timeseries/%s %s: the continued run would start a new, short file"
                            % (fn, "missing" if sc is None else "empty"))
            continue
        if sc["bad"]:
            problems.append("timeseries/%s: %d damaged line(s)" % (fn, len(sc["bad"])))
        if sc["gaps"]:
            problems.append("timeseries/%s: %d gap(s), first t = %.6g to %.6g"
                            % (fn, len(sc["gaps"]), sc["gaps"][0][0], sc["gaps"][0][1]))
        if tc is not None and fn == "nusselt.dat":
            t_last = sc["rows"][-1][0]
            dt = sc["rows"][-1][1] or 0.0
            tol = 1e-4 + (every * dt if dt else 0.0)
            if t_last > tc + tol:
                problems.append("nusselt.dat ends at t = %.6g, after the checkpoint (t = %.6g): "
                                "t = %.6g..%.6g would be written twice" % (t_last, tc, tc, t_last))
                fix = ("after", t_last, tc)
            elif t_last < tc - tol:
                problems.append("nusselt.dat ends at t = %.6g, before the checkpoint (t = %.6g): "
                                "rows in between are missing" % (t_last, tc))
                fix = ("before", t_last, tc)
    if fix and len(problems) != 1:
        fix = None                       # other problems too: leave it to a person
    return problems, notes, fix


def complete_checkpoints(rd):
    """[(time, folder name)] of the complete ckpt_* folders of a run, oldest first."""
    d = os.path.join(rd, "checkpoints")
    out = []
    for x in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not x.startswith("ckpt_"):
            continue
        meta = read_keys(os.path.join(d, x, "meta.txt"))
        try:
            t = float(meta["time"])
            nt, nr, nz = (int(meta[k]) for k in ("Nt_total", "Nr_total", "Nz_total"))
        except (KeyError, ValueError):
            continue
        fb = os.path.join(d, x, "fields.bin")
        if stab_ok(os.path.join(d, x, "stab.bin")) and os.path.isfile(fb) \
                and os.path.getsize(fb) == 40 * (nt + 2) * (nr + 2) * (nz + 2):
            out.append((t, x))
    return sorted(out)


def relink_latest(rd, ck):
    lnk = os.path.join(rd, "checkpoints", "latest")
    tmp = lnk + ".tmp_relink"
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(ck, tmp)
    os.replace(tmp, lnk)


def fill_rows(rd, name, tc, src_root, every):
    """Append to each time series the rows (t_last, tc] taken from the same run in src_root (e.g. the
    old home1 copy, where the job kept writing).  Only if the source has the file's last row with the
    same text (same trajectory) and reaches tc.  All three files are checked before any is changed.
    Returns a message, or None if it cannot be done."""
    new = {}
    for fn in ("nusselt.dat", "ra_eff.dat", "cells.dat"):
        dst = scan_series(os.path.join(rd, "timeseries", fn), every if fn == "nusselt.dat" else None)
        src = scan_series(os.path.join(src_root, name, "timeseries", fn), None)
        if not dst or not dst["rows"] or not src or not src["rows"]:
            return None
        t_last, _, i_last = dst["rows"][-1]
        last_line = dst["lines"][i_last].rstrip()
        tol = 1e-4 + 1e-9 * abs(tc)
        match = [i for t, _, i in src["rows"] if abs(t - t_last) <= 1e-9 * max(1.0, abs(t))]
        if not match or src["lines"][match[-1]].rstrip() != last_line:
            return None                                  # not the same run history
        add = [src["lines"][i].rstrip() for t, _, i in src["rows"] if t_last + 1e-12 < t <= tc + tol
               and i > match[-1]]
        if not add or abs(float(add[-1].split()[0]) - tc) > tol + 1e-6:
            return None                                  # the source does not reach the checkpoint
        new[fn] = (dst, i_last, add)
    for fn, (dst, i_last, add) in new.items():
        p = os.path.join(rd, "timeseries", fn)
        tmp = p + ".tmp_fill"
        with open(tmp, "wb") as f:
            f.write(b"\n".join(l.rstrip() for l in dst["lines"][:i_last + 1]) + b"\n" + b"\n".join(add) + b"\n")
        os.replace(tmp, p)
    return "filled %d row(s) from %s" % (len(new["nusselt.dat"][2]), src_root)


def repair_pending(rd, name, fix, fill_from):
    """Make the time series end at the checkpoint the run will start from.  Returns a message, or
    None if the run could not be repaired."""
    kind, t_last, tc = fix
    inp = read_keys(os.path.join(rd, name + ".in"))
    every = int(float(inp.get("timeseries_every", "10")))
    series = {fn: scan_series(os.path.join(rd, "timeseries", fn), None)
              for fn in ("nusselt.dat", "ra_eff.dat", "cells.dat")}
    if kind == "after":
        trim_series(rd, series, tc)
        return "time series cut back to the checkpoint time %.6g" % tc
    if fill_from:
        msg = fill_rows(rd, name, tc, fill_from, every)
        if msg:
            return msg
    t_min = min(s["rows"][-1][0] for s in series.values() if s and s["rows"])
    earlier = [(t, x) for t, x in complete_checkpoints(rd) if t <= t_min + 1e-4]
    if not earlier:
        return None
    t_e, ck = earlier[-1]
    trim_series(rd, series, t_e)
    relink_latest(rd, ck)
    return "restarts from the earlier checkpoint %s (t = %.6g); time series cut back to it" % (ck, t_e)


def check_run(rd, name, a):
    """Returns (problems, remedy, info) for one run; remedy is None, 'continue' or 'rerun'."""
    problems, info = [], []
    inp = read_keys(os.path.join(rd, name + ".in"))
    every = int(float(inp.get("timeseries_every", "10")))
    st = read_keys(os.path.join(rd, "STATUS"))
    reason = st.get("reason", "")
    if not os.path.exists(os.path.join(rd, "STATUS")):
        problems.append("no STATUS file: the job ended without finishing (killed, crashed or disk full)")
    elif not reason or "time" not in st:
        problems.append("STATUS file incomplete")
    # checkpoint
    ck = os.path.join(rd, "checkpoints", "latest")
    tc = None
    if os.path.isdir(ck):
        meta = read_keys(os.path.join(ck, "meta.txt"))
        try:
            tc = float(meta["time"])
        except (KeyError, ValueError):
            tc = None
        if tc is None or not stab_ok(os.path.join(ck, "stab.bin")) or \
                not os.path.isfile(os.path.join(ck, "fields.bin")) or os.path.getsize(os.path.join(ck, "fields.bin")) == 0:
            info.append("latest checkpoint is incomplete")
            tc = None
    # time series
    series = {}
    first_damage = None
    for fn in ("nusselt.dat", "ra_eff.dat", "cells.dat"):
        p = os.path.join(rd, "timeseries", fn)
        s = scan_series(p, every if fn == "nusselt.dat" else None)
        series[fn] = s
        if s is None:
            problems.append("timeseries/%s missing" % fn)
            first_damage = -1.0
            continue
        if not s["rows"]:
            problems.append("timeseries/%s has no data" % fn)
            first_damage = -1.0
            continue
        for ln in s["bad"]:
            # time of the damage = time of the last good row before that line
            before = [r[0] for r in s["rows"] if r[2] < ln - 1]
            td = before[-1] if before else -1.0
            first_damage = td if first_damage is None else min(first_damage, td)
        if s["bad"]:
            problems.append("timeseries/%s: %d damaged line(s)%s" % (fn, len(s["bad"]),
                            " (incl. a cut-off last line)" if s["partial_end"] else ""))
        for g0, g1 in s["gaps"]:
            first_damage = g0 if first_damage is None else min(first_damage, g0)
        if s["gaps"]:
            problems.append("timeseries/%s: %d gap(s), first from t = %.6g to %.6g (rows not written)"
                            % (fn, len(s["gaps"]), s["gaps"][0][0], s["gaps"][0][1]))
    nu = series.get("nusselt.dat")
    t_last = nu["rows"][-1][0] if nu and nu["rows"] else None
    if reason and "time" in st and t_last is not None:
        try:
            if abs(float(st["time"]) - t_last) > 1e-4 + 1e-8 * abs(t_last):
                problems.append("nusselt.dat ends at t = %.6g, STATUS says t = %.6g" % (t_last, float(st["time"])))
        except ValueError:
            pass
    # output files
    bad_out = check_outputs(rd)
    early_out = [b for b in bad_out if tc is None or b[1] is None or b[1] <= tc]
    if bad_out:
        problems.append("%d damaged output file(s) (e.g. %s)" % (len(bad_out), bad_out[0][0]))
    # messages
    try:
        with open(os.path.join(rd, "log", "run.log"), errors="replace") as f:
            nwarn = sum("could NOT be written" in line for line in f)
        if nwarn:
            info.append("run.log: %d checkpoint(s) could not be written" % nwarn)
    except OSError:
        pass
    nq = 0
    for x in os.listdir(rd):
        if x.startswith("slurm_") and x.endswith(".out"):
            try:
                with open(os.path.join(rd, x), errors="replace") as f:
                    nq += sum(bool(QUOTA_MSG.search(line)) for line in f)
            except OSError:
                pass
    if nq:
        info.append("slurm output: %d 'disk quota / no space' message(s)" % nq)
    if "diverged" in reason.lower():
        info.append("the run diverged (not a write problem; not resubmitted)")
        return problems, None, info, tc, series
    if not problems:
        if a.wall_time and reason.lower().startswith("wall time") and tc is not None:
            return ["stopped at the wall time"], "continue", info, tc, series
        return [], None, info, tc, series
    # choose the remedy
    only_outputs = len(problems) == 1 and bool(bad_out)       # STATUS and time series are fine
    if only_outputs and not (a.rerun_damaged_outputs and early_out):
        if early_out:
            info.append("damaged output files from before the last checkpoint: --rerun-damaged-outputs to rerun")
            return problems, None, info, tc, series
        return problems, "continue", info, tc, series
    early_damage = first_damage is not None and (tc is None or first_damage < tc)
    if tc is None or early_damage or (a.rerun_damaged_outputs and early_out):
        remedy = "rerun"
    else:
        remedy = "continue"
        if early_out:
            info.append("%d damaged output file(s) from before the checkpoint stay damaged "
                        "(--rerun-damaged-outputs to rerun)" % len(early_out))
    return problems, remedy, info, tc, series


def trim_series(rd, series, tc):
    """Cut the three .dat files back to the checkpoint time tc (keep header and rows t <= tc up
    to the last such row in file order; drop everything after, including broken lines)."""
    for fn, s in series.items():
        if s is None:
            continue
        keep = -1
        for t, _, i in s["rows"]:
            if t <= tc + 1e-9 * abs(tc) + 1e-9:    # times are printed with 11 digits
                keep = i
        lines = s["lines"]
        if keep < 0:          # no data row before tc: keep only the header lines
            new = [l for l in lines if l[:1] == b"#"]
        else:
            new = lines[:keep + 1]
        p = os.path.join(rd, "timeseries", fn)
        tmp = p + ".tmp_trim"
        with open(tmp, "wb") as f:
            f.write(b"\n".join(new) + b"\n")
        os.replace(tmp, p)


def sbatch(name, rd, a):
    inp = os.path.join(rd, name + ".in")
    cmd = ["sbatch", "--job-name=" + name, "--output=" + os.path.join(rd, "slurm_%j.out")] \
        + shlex.split(a.sbatch_args) + [a.slurm, inp]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        code, out, err = r.returncode, r.stdout, r.stderr
    except OSError as e:
        code, out, err = 1, "", str(e)
    if code != 0:
        return None, err.strip()
    m = re.search(r"(\d+)\s*$", out.strip())
    return (m.group(1) if m else out.strip()), ""


def main():
    ap = argparse.ArgumentParser(description="Check run files and resubmit damaged runs",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("runs_dir", nargs="?", default=default_runs_dir())
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--rerun-damaged-outputs", action="store_true")
    ap.add_argument("--wall-time", action="store_true")
    ap.add_argument("--slurm", default="scripts/submit.slurm")
    ap.add_argument("--sbatch-args", default="")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--queued", action="store_true")
    ap.add_argument("--fill-from")
    a = ap.parse_args()
    if not os.path.isdir(a.runs_dir):
        sys.exit("no directory " + a.runs_dir)
    if a.fix and not a.queued and not os.path.isfile(a.slurm):
        sys.exit("no job script %s (run this from rbc/, or give --slurm)" % a.slurm)

    jobs = set()
    states = collections.defaultdict(list)            # job name -> states of its jobs
    jobids = collections.defaultdict(list)            # job name -> job ids
    try:
        r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j %T %i"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        for x in r.stdout.splitlines():
            p = x.split()
            if p:
                states[p[0]].append(p[1] if len(p) > 1 else "?")
                if len(p) > 2:
                    jobids[p[0]].append(p[2])
        jobs = set(states)
    except OSError:
        print("WARNING: squeue not found; cannot tell which runs are still queued or running")
        if a.queued:
            sys.exit("--queued needs squeue")

    if a.queued:
        pend = sorted(n for n, s in states.items() if "PENDING" in s and NAME.match(n)
                      and (not a.only or any(fnmatch.fnmatch(n, p) for p in a.only)))
        nrun = sum(1 for n, s in states.items() if "RUNNING" in s and NAME.match(n))
        print("checking the runs of %d pending job(s) in %s (%d running job(s) not checked) ..."
              % (len(pend), a.runs_dir, nrun), flush=True)
        n_ok = n_new = n_bad = 0
        fixable = []
        for k, name in enumerate(pend):
            if k and k % 25 == 0:
                print("  ... %d of %d checked" % (k, len(pend)), flush=True)
            problems, notes, fix = check_pending(os.path.join(a.runs_dir, name), name, len(states[name]))
            if fix and len(states[name]) == 1:
                fixable.append((name, fix))
            if problems:
                n_bad += 1
                print("  %s: PROBLEM: %s" % (name, problems[0] + (" (+%d more)" % (len(problems) - 1)
                                                                   if len(problems) > 1 else "")), flush=True)
                if a.verbose:
                    for p in problems[1:] + notes:
                        print("        " + p)
            else:
                if "new run (starts at t = 0)" in notes:
                    n_new += 1
                else:
                    n_ok += 1
                if a.verbose and notes:
                    print("  %s: OK (%s)" % (name, "; ".join(notes)))
        print("%d pending run(s) ready to continue, %d new run(s) ready to start, %d with problems"
              % (n_ok, n_new, n_bad))
        if not a.fix:
            if fixable:
                print("%d of them (time series not ending at the checkpoint) can be repaired with --queued --fix"
                      " [--fill-from OLD_RUNS_DIR]" % len(fixable))
            elif n_bad:
                print("hold a job before repairing its run:  scontrol hold <jobid>  ...  scontrol release <jobid>")
            return
        if not fixable:
            print("nothing that --fix can repair")
            return
        if a.fill_from and not os.path.isdir(a.fill_from):
            sys.exit("no folder " + a.fill_from)
        print("will repair %d run(s): each job is held, its files fixed, then released%s" % (
            len(fixable), "; missing rows are taken from %s where possible, otherwise the run restarts "
            "from an earlier checkpoint" % a.fill_from if a.fill_from else
            "; runs with missing rows restart from an earlier checkpoint (give --fill-from to copy the rows instead)"))
        if not a.yes:
            ans = input("Go ahead? [y/N] ")
            if ans.strip().lower() not in ("y", "yes"):
                print("nothing changed")
                return
        logf = log_file(a.runs_dir, "resubmitted_runs.csv")
        for name, fix in fixable:
            rd = os.path.join(a.runs_dir, name)
            ids = jobids.get(name, [])
            if len(ids) != 1:
                print("  %s: skipped (job id not found)" % name); continue
            jid = ids[0]
            if subprocess.call(["scontrol", "hold", jid]) != 0:
                print("  %s: skipped (could not hold job %s)" % (name, jid)); continue
            try:
                r = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%T"], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, universal_newlines=True)
                if r.stdout.strip() != "PENDING":
                    print("  %s: skipped, job %s is %s now" % (name, jid, r.stdout.strip() or "gone")); continue
                msg = repair_pending(rd, name, fix, a.fill_from)
                problems, _, left = check_pending(rd, name, 1)
                if msg is None:
                    print("  %s: NOT repaired (no source rows and no earlier complete checkpoint)" % name)
                elif problems:
                    print("  %s: %s, but still: %s" % (name, msg, problems[0]))
                else:
                    print("  %s: %s" % (name, msg))
                    new = not os.path.exists(logf)
                    with open(logf, "a", newline="") as f:
                        w = csv.writer(f)
                        if new:
                            w.writerow(["date", "run", "action", "problem", "job_id"])
                        w.writerow([time.strftime("%Y-%m-%d %H:%M"), name, "queued fix: " + msg,
                                    "time series end at t = %.6g, checkpoint at %.6g" % (fix[1], fix[2]), jid])
            finally:
                subprocess.call(["scontrol", "release", jid])
        print("listed in " + logf)
        return

    names = sorted(d for d in os.listdir(a.runs_dir) if NAME.match(d) and os.path.isdir(os.path.join(a.runs_dir, d))
                   and os.path.isfile(os.path.join(a.runs_dir, d, d + ".in"))
                   and (not a.only or any(fnmatch.fnmatch(d, p) for p in a.only)))
    print("checking %d run(s) in %s (%d job(s) of yours in the queue) ..." % (len(names), a.runs_dir, len(jobs)), flush=True)
    todo = {"continue": [], "rerun": []}
    n_ok = n_busy = 0
    for k, name in enumerate(names):
        if k and k % 25 == 0:
            print("  ... %d of %d checked" % (k, len(names)), flush=True)
        if name in jobs:
            n_busy += 1
            continue
        rd = os.path.join(a.runs_dir, name)
        problems, remedy, info, tc, series = check_run(rd, name, a)
        if not problems and not (a.verbose and info):
            n_ok += 1
            continue
        if not problems:
            n_ok += 1
            print("  %s: OK (%s)" % (name, "; ".join(info)))
            continue
        line = "  %s: %s -> %s" % (name, problems[0] + (" (+%d more)" % (len(problems) - 1) if len(problems) > 1 else ""),
                                   remedy or "nothing to do")
        print(line, flush=True)
        if a.verbose:
            for p in problems[1:] + info:
                print("        " + p)
        if remedy:
            todo[remedy].append((remedy, name, rd, tc, series, problems))

    print("%d run(s) fine, %d queued or running (not checked), %d to continue from their checkpoint, "
          "%d to rerun from the start" % (n_ok, n_busy, len(todo["continue"]), len(todo["rerun"])))
    if not a.fix:
        if todo["continue"] or todo["rerun"]:
            print("nothing changed (report only); add --fix to repair and resubmit"
                  + (", and --rerun for the runs that must start again" if todo["rerun"] else ""))
        return
    acts = todo["continue"] + (todo["rerun"] if a.rerun else [])
    if not acts:
        if todo["rerun"]:
            print("the remaining runs need --rerun")
        return
    try:
        q = subprocess.run(["myquota"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        print("current quota (myquota):\n" + q.stdout.strip())
    except OSError:
        pass
    if not a.yes:
        ans = input("Repair and resubmit %d run(s) from their checkpoint%s? [y/N] " % (
            len(todo["continue"]), " and restart %d from t = 0" % len(todo["rerun"]) if a.rerun and todo["rerun"] else ""))
        if ans.strip().lower() not in ("y", "yes"):
            print("nothing changed")
            return
    logf = log_file(a.runs_dir, "resubmitted_runs.csv", move=a.fix)
    stamp = time.strftime("%Y%m%d-%H%M")
    for remedy, name, rd, tc, series, problems in acts:
        if remedy == "continue":
            trim_series(rd, series, tc)
            stp = os.path.join(rd, "STATUS")
            if os.path.exists(stp):
                os.replace(stp, stp + ".old")
            what = "continue from t = %.6g" % tc
        elif not os.path.isdir(os.path.join(rd, "timeseries")) and not os.path.isdir(os.path.join(rd, "checkpoints")):
            what = "submitted (it had never run)"            # nothing to keep: submit as it is
        else:
            bad = os.path.join(a.runs_dir, "bad_%s_%s" % (name, stamp))
            os.rename(rd, bad)
            os.makedirs(rd)
            with open(os.path.join(bad, name + ".in")) as fi, open(os.path.join(rd, name + ".in"), "w") as fo:
                fo.write(fi.read())
            what = "rerun from t = 0 (old files in %s)" % os.path.basename(bad)
        inp = os.path.join(rd, name + ".in")                       # the job must write to this folder
        with open(inp) as f:
            text = f.read()
        with open(inp, "w") as f:
            f.write(set_key(text, "run_dir", os.path.realpath(rd)))
        job, err = sbatch(name, rd, a)
        if job is None:
            print("  %s: repaired but sbatch FAILED (%s); stopping" % (name, err))
            break
        print("  %s: %s; job %s" % (name, what, job))
        new = not os.path.exists(logf)
        with open(logf, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["date", "run", "action", "problem", "job_id"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), name, what, problems[0], job])
    print("listed in " + logf)


if __name__ == "__main__":
    main()
