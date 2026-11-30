#!/usr/bin/env python3
"""Continue the runs that stopped because they reached their end time, with a longer end time.
(Optionally also runs that stopped as "Nusselt number stabilized", with a stricter stopping test.)

The script looks at every run directory in runs/ and reads its STATUS file.  A run is extended
when  reason = end time reached  -- not when its Nusselt number stabilized, it diverged, it hit
max_steps or the wall time, or it is still running (no STATUS file).  For each such run it
  1. raises  t_end  in the run's input file  runs/NAME/NAME.in  (default: twice the old value),
  2. submits it again:  sbatch --job-name=NAME --output=runs/NAME/slurm_%j.out
                               scripts/submit.slurm runs/NAME/NAME.in
  3. renames  STATUS  to  STATUS.old , so the run counts as running again and a second call of
     this script does not submit it twice.
The new job CONTINUES the run from its last checkpoint (the solver writes one when it stops,
and the input must have  restart = auto ); the time series are appended, nothing is recomputed.

Usage (from rbc/):
  python3 scripts/extend_runs.py [runs_dir] [options]
  (runs_dir default: /scratch1/$USER/rbc3d/runs if that folder exists, else runs; RBC_RUNS overrides)
Before submitting, run_dir in the input is set to the absolute path of the run folder, so the job
writes there wherever the folder is (for example after moving runs from home1 to scratch1).
Examples:
  python3 scripts/extend_runs.py --dry-run                    # list what would be extended
  python3 scripts/extend_runs.py                              # t_end x 2 for every such run
  python3 scripts/extend_runs.py --add 5000                   # t_end + 5000
  python3 scripts/extend_runs.py --t-end 20000                # t_end = 20000
  python3 scripts/extend_runs.py --only 'Asp005_Ra3e8_i_*' --factor 1.5
  python3 scripts/extend_runs.py --max-t-end 40000            # never extend beyond t = 40000
  # continue STABILIZED runs with a longer stabilization window (and a new end time):
  python3 scripts/extend_runs.py --also-stabilized --only 'Asp005_Ra281e8_i_n1*' \
        --set stab_window=1000 stab_tol=1e-4 --t-end 30000
Options:
  --factor F          new t_end = F x old t_end (default 2)
  --add T             new t_end = old t_end + T
  --t-end T           new t_end = T (runs already at or beyond T are skipped)
  --max-t-end T       upper limit: the new t_end is cut to T, and runs already there are skipped
  --only PATTERN [..] only run names matching these shell patterns (quote them)
  --also-wall-time    also resubmit runs that stopped at the wall time (t_end unchanged)
  --also-stabilized   also continue runs that stopped as "Nusselt number stabilized".  Needs --set
                      with a changed stab_window, stab_tol or t_min_stab (otherwise the run would
                      stop again at once).  Their t_end stays unless --t-end/--add/--factor is given.
                      The checkpoint keeps the whole Nu history, so the new test applies at once.
  --set KEY=VALUE [..] write these keys into the input of every run that is continued, e.g.
                      --set stab_window=1000 stab_tol=1e-4   (also works for end-time runs)
  --slurm FILE        job script (default scripts/submit.slurm)
  --sbatch-args="..." extra sbatch options, written with the = sign
  --dry-run           only print what would be done
If checkpoints/latest is missing (for example a run copied back from a drive copy made without
links), it is recreated to point at the newest complete ckpt_* folder; without it the solver would
start again from t = 0.
Every extension is listed in  extended_runs.csv  in the folder that holds runs_dir (rbc3d/)  (date, run, old and new t_end, job,
changed keys).
Works with Python 3.6 and needs no extra modules.
"""
import argparse, csv, fnmatch, os, re, shlex, subprocess, sys, time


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


def read_keys(fn):
    out = {}
    try:
        with open(fn, errors="replace") as f:
            for line in f:
                s = line.split("#")[0]
                if "=" in s:
                    k, v = s.split("=", 1)
                    out.setdefault(k.strip(), v.strip())
    except OSError:
        pass
    return out


def set_key(text, key, value):
    pat = re.compile(r"^(\s*" + re.escape(key) + r"\s*=\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
    if pat.search(text):
        return pat.sub(lambda m: m.group(1) + str(value) + m.group(3), text, count=1)
    return text.rstrip("\n") + "\n%s = %s\n" % (key, value)


def find_input(rd, name):
    f = os.path.join(rd, name + ".in")
    if os.path.isfile(f):
        return f
    ins = [x for x in os.listdir(rd) if x.endswith(".in")]
    return os.path.join(rd, ins[0]) if len(ins) == 1 else None


def has_checkpoint(rd):
    d = os.path.join(rd, "checkpoints")
    return os.path.isdir(d) and any(True for _ in os.listdir(d))


def ensure_latest(rd, dry):
    """Make sure checkpoints/latest points at a checkpoint.  Returns (ok, message)."""
    d = os.path.join(rd, "checkpoints")
    lnk = os.path.join(d, "latest")
    if os.path.isdir(lnk) and os.path.isfile(os.path.join(lnk, "meta.txt")):
        return True, ""
    good = sorted(x for x in os.listdir(d) if x.startswith("ckpt_")
                  and all(os.path.isfile(os.path.join(d, x, f)) and os.path.getsize(os.path.join(d, x, f)) > 0
                          for f in ("meta.txt", "fields.bin", "stab.bin")))
    if not good:
        return False, "no complete ckpt_* folder in " + d
    if not dry:
        if os.path.lexists(lnk):
            os.remove(lnk)                    # broken link
        os.symlink(good[-1], lnk)
    return True, "checkpoints/latest %s -> %s" % ("would be recreated" if dry else "recreated", good[-1])


def main():
    ap = argparse.ArgumentParser(description="Extend the runs that stopped at their end time",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("runs_dir", nargs="?", default=default_runs_dir())
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--factor", type=float)
    g.add_argument("--add", type=float)
    g.add_argument("--t-end", type=float)
    ap.add_argument("--max-t-end", type=float)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--also-wall-time", action="store_true")
    ap.add_argument("--also-stabilized", action="store_true")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--slurm", default="scripts/submit.slurm")
    ap.add_argument("--sbatch-args", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if not os.path.isdir(a.runs_dir):
        sys.exit("no directory " + a.runs_dir)
    if a.factor is not None and a.factor <= 1:
        sys.exit("--factor must be larger than 1")
    if a.add is not None and a.add <= 0:
        sys.exit("--add must be positive")
    sets = []
    for kv in a.set:
        if "=" not in kv or not re.match(r"^[A-Za-z_]\w*$", kv.split("=", 1)[0].strip()):
            sys.exit("--set wants KEY=VALUE, got " + kv)
        k, v = kv.split("=", 1)
        sets.append((k.strip(), v.strip()))
    stab_keys = {"stab_window", "stab_tol", "t_min_stab"}
    explicit_t = a.t_end is not None or a.add is not None or a.factor is not None
    if not a.dry_run and not os.path.isfile(a.slurm):
        sys.exit("no job script %s (run this from rbc/, or give --slurm)" % a.slurm)

    print("runs folder: " + os.path.abspath(a.runs_dir))
    counts = {"extended": 0, "resubmitted": 0, "skipped": 0, "other": 0}
    rows = []
    for name in sorted(os.listdir(a.runs_dir)):
        rd = os.path.join(a.runs_dir, name)
        if not os.path.isdir(rd):
            continue
        if a.only and not any(fnmatch.fnmatch(name, p) for p in a.only):
            continue
        if os.path.exists(os.path.join(rd, ".push_partial")):
            print("  %s: SKIPPED, push_runs.py is still copying it (try again when it is done)" % name)
            counts["skipped"] += 1; continue
        status = os.path.join(rd, "STATUS")
        st = read_keys(status)
        reason = st.get("reason", "").lower()
        end_time = reason.startswith("end time")
        wall = a.also_wall_time and reason.startswith("wall time")
        stab = a.also_stabilized and reason.startswith("nusselt number stabilized")
        if not (end_time or wall or stab):
            counts["other"] += 1          # stabilized, diverged, max_steps, running, ...
            continue

        inp = find_input(rd, name)
        if inp is None:
            print("  %s: SKIPPED, no input file %s.in in the run directory" % (name, name)); counts["skipped"] += 1; continue
        keys = read_keys(inp)
        if keys.get("restart", "auto") != "auto":
            print("  %s: SKIPPED, its input has restart = %s (needs restart = auto to continue)" % (name, keys.get("restart")))
            counts["skipped"] += 1; continue
        if not has_checkpoint(rd):
            print("  %s: SKIPPED, no checkpoint in %s/checkpoints" % (name, rd)); counts["skipped"] += 1; continue
        try:
            old = float(keys["t_end"])
        except (KeyError, ValueError):
            print("  %s: SKIPPED, cannot read t_end from %s" % (name, inp)); counts["skipped"] += 1; continue

        if stab:
            changed = [k for k, v in sets if k in stab_keys and keys.get(k) != v]
            if not changed:
                print("  %s: SKIPPED, stabilized and --set changes no stab_window/stab_tol/t_min_stab "
                      "(it would stop again at once)" % name)
                counts["skipped"] += 1; continue
        new = old
        if stab and explicit_t:
            new = a.t_end if a.t_end is not None else old + a.add if a.add is not None else old * a.factor
            if a.max_t_end is not None:
                new = min(new, a.max_t_end)
        if stab:
            try:
                t_stop = float(st.get("time", "0"))
            except ValueError:
                t_stop = 0.0
            if new <= t_stop * (1 + 1e-9):
                print("  %s: SKIPPED, it stopped at t = %g and t_end would be %g; give a larger --t-end"
                      % (name, t_stop, new))
                counts["skipped"] += 1; continue
        if end_time:
            new = a.t_end if a.t_end is not None else old + a.add if a.add is not None else old * (a.factor or 2.0)
            if a.max_t_end is not None:
                new = min(new, a.max_t_end)
            if new <= old * (1 + 1e-12):
                print("  %s: SKIPPED, t_end = %g is already at the requested end time or the limit" % (name, old))
                counts["skipped"] += 1; continue

        ok, msg = ensure_latest(rd, a.dry_run)
        if not ok:
            print("  %s: SKIPPED, %s" % (name, msg)); counts["skipped"] += 1; continue
        if msg:
            print("  %s: %s" % (name, msg))

        cmd = ["sbatch", "--job-name=" + name, "--output=" + os.path.join(rd, "slurm_%j.out")] \
            + shlex.split(a.sbatch_args) + [a.slurm, inp]
        if end_time or (stab and new != old):
            what = "t_end %g -> %g" % (old, new)
        elif stab:
            what = "stabilized, t_end %g unchanged" % old
        else:
            what = "stopped at the wall time, t_end %g unchanged" % old
        changes = " ".join("%s=%s" % kv for kv in sets if keys.get(kv[0]) != kv[1])
        if changes:
            what += "; " + changes
        if a.dry_run:
            print("  %s: %s (stopped at t = %s); would run: %s" % (name, what, st.get("time", "?"), " ".join(cmd)))
            counts["extended" if new != old else "resubmitted"] += 1
            continue

        text = open(inp).read()
        new_text = set_key(text, "run_dir", os.path.realpath(rd))     # absolute: the job writes here
        if new != old:
            new_text = set_key(new_text, "t_end", "%g" % new)
        for k, v in sets:
            new_text = set_key(new_text, k, v)
        with open(inp, "w") as f:
            f.write(new_text)
        try:
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            code, out, err = r.returncode, r.stdout, r.stderr
        except OSError as e:
            code, out, err = 1, "", str(e)
        if code != 0:
            with open(inp, "w") as f:          # put the old end time back
                f.write(text)
            print("  %s: sbatch FAILED (%s); input left unchanged" % (name, err.strip()))
            print("  stopping here")
            break
        m = re.search(r"(\d+)\s*$", out.strip())
        job = m.group(1) if m else out.strip()
        os.replace(status, status + ".old")
        print("  %s: %s; job %s" % (name, what, job))
        counts["extended" if new != old else "resubmitted"] += 1
        rows.append([time.strftime("%Y-%m-%d %H:%M"), name, "%g" % old, "%g" % new, job, changes])

    verb = "would be " if a.dry_run else ""
    print("%d run(s) %sextended, %d %sresubmitted unchanged, %d skipped, %d left alone (stabilized, running, diverged, ...)"
          % (counts["extended"], verb, counts["resubmitted"], verb, counts["skipped"], counts["other"]))
    if counts["other"] and not a.also_stabilized:
        print("(stabilized runs are left alone; add --also-stabilized with --set stab_window=... to continue them)")
    if rows:
        logf = log_file(a.runs_dir, "extended_runs.csv")
        new_file = not os.path.exists(logf)
        with open(logf, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["date", "run", "old_t_end", "new_t_end", "job_id", "changed_keys"])
            w.writerows(rows)
        print("listed in " + logf)


if __name__ == "__main__":
    main()
