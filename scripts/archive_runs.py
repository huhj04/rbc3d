#!/usr/bin/env python3
"""Remove finished run directories from Discovery once they are safely on the external drive.

Run this ON YOUR MAC (the computer the external drive is plugged into), not on Discovery.
For every run directory  Asp...  in the Discovery runs folder the script
  1. keeps only runs whose STATUS says "Nusselt number stabilized" and that no Slurm job of
     yours is running or waiting for (job name = run name, as submit_trials.py and
     extend_runs.py name them),
  2. checks that the copy on the external drive is complete: every file of the Discovery copy
     must exist there with the same size (with --checksum also the same MD5 checksum);
     extra files on the drive (for example macOS ._ files) do not matter,
  3. checks that the copied timeseries/nusselt.dat agrees with the STATUS file: its last time
     equals the STATUS time, and (for stabilized runs) Nu_hot and Nu_cold really vary by less
     than stab_tol over the last stab_window time units -- the solver's own test, with the
     stab_tol and stab_window of the run's input (insulating sidewall: Nu_hot and Nu_cold must
     also agree within max(stab_tol, 1e-3), and the kinetic energy must have settled too),
  4. lists every run it will remove in Discovery's  rbc3d/submitted_trials.csv  (next to runs/; if it is not
     there yet), so submit_trials.py never reuses its trial number,
  5. after one confirmation, deletes the verified directories on Discovery.
Runs that fail a check are left alone and listed with the reason.  Every removal is logged in
archived_runs.csv  in the folder that holds the local runs folder (rbc3d/)
(date, run, files, bytes, check used).

SSH: the script opens ONE connection and reuses it for every step, so you type your password
and approve Duo only once.

Usage (on the Mac, from the rbc3d folder):
  python3 scripts/archive_runs.py --dry-run                   # report only, delete nothing
  python3 scripts/archive_runs.py                             # check, ask once, delete
  python3 scripts/archive_runs.py --copy                      # copy missing files first (rsync), then the same
  python3 scripts/archive_runs.py --checksum                  # compare MD5 checksums, not only sizes
  python3 scripts/archive_runs.py --only 'Asp005_Ra3*_i_n1*'  # only matching run names (quote them)
Options:
  --host USER@HOST     Discovery login (default jmhuh@discovery.usc.edu, or an alias from
                       ~/.ssh/config)
  --remote DIR         runs folder on Discovery (default /scratch1/jmhuh/rbc3d/runs; before the
                       move to scratch1 it was /home1/jmhuh/simulations/rbc3d/rbc/runs)
  --local DIR          runs folder on the external drive
                       (default /Volumes/Haeil_SSD/simulations/rbc3d/runs)
  --only PATTERN [..]  only run names matching these shell patterns
  --also-end-time      also remove runs that stopped at their end time (they can then no longer
                       be extended with extend_runs.py from Discovery)
  --copy               first copy each candidate from Discovery to the drive with rsync -a
                       (only new or changed files are transferred), then verify
  --checksum           verify with MD5 checksums as well as sizes (reads every file on both
                       sides: slow, about 2-3 GB per run)
  --yes                do not ask for confirmation before deleting
  --dry-run            check and report, delete nothing
  --host -             testing only: treat this computer as "Discovery"
Needs only Python 3.6+ and ssh (rsync for --copy).
"""
import argparse, csv, fnmatch, hashlib, os, re, shlex, subprocess, sys, tempfile, time

NAME = re.compile(r"^Asp[0-9A-Za-z._+-]+$")


class Remote:
    """Runs shell commands on Discovery over one shared SSH connection."""

    def __init__(self, host):
        self.host = host
        self.ctl = os.path.join(tempfile.gettempdir(), "rbc-archive-%d" % os.getpid())
        self.opts = ["-o", "ControlMaster=auto", "-o", "ControlPath=" + self.ctl, "-o", "ControlPersist=900",
                     "-o", "ServerAliveInterval=60"]

    def run(self, script, check=True):
        if self.host == "-":
            cmd = ["bash", "-c", script]
        else:
            cmd = ["ssh"] + self.opts + [self.host, "bash -s"]
        r = subprocess.run(cmd, input=script if self.host != "-" else None, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        if check and r.returncode != 0:
            sys.exit("command on %s failed (exit %d):\n%s" % (self.host, r.returncode, r.stderr.strip()))
        return r.stdout

    def rsync_from(self, remote_dir, local_parent):
        src = remote_dir if self.host == "-" else "%s:%s" % (self.host, remote_dir)
        cmd = ["rsync", "-a", src, local_parent]
        if self.host != "-":
            cmd[1:1] = ["-e", "ssh " + " ".join(shlex.quote(o) for o in self.opts)]
        try:
            return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        except OSError as e:                  # rsync not installed
            sys.exit("--copy needs rsync: %s" % e)

    def close(self):
        if self.host != "-":
            subprocess.run(["ssh"] + self.opts + ["-O", "exit", self.host],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def remote_inventory(rem, rdir):
    """{run: STATUS reason} on Discovery, and the names of your queued or running jobs."""
    out = rem.run('''cd %s || exit 3
for d in Asp*/; do
  d=${d%%/}; [ -d "$d" ] || continue
  r=$(sed -n 's/^reason *= *//p' "$d/STATUS" 2>/dev/null | head -1)
  printf 'RUN\\t%%s\\t%%s\\n' "$d" "$r"
done
if command -v squeue >/dev/null 2>&1; then squeue -u "$USER" -h -o '%%j' | sed 's/^/JOB\\t/'; fi
''' % shlex.quote(rdir))
    runs, jobs = {}, set()
    for line in out.splitlines():
        p = line.split("\t")
        if p[0] == "RUN" and len(p) >= 2:
            runs[p[1]] = p[2] if len(p) > 2 else ""
        elif p[0] == "JOB" and len(p) > 1:
            jobs.add(p[1].strip())
    return runs, jobs


def remote_files(rem, rdir, names, checksum):
    """{run: {relative path: size or md5}} for the given runs on Discovery (regular files only)."""
    q = " ".join(shlex.quote(n) for n in names)
    if checksum:
        script = "cd %s && for d in %s; do find \"$d\" -type f -exec md5sum {} + ; done" % (shlex.quote(rdir), q)
    else:
        script = "cd %s && for d in %s; do find \"$d\" -type f -printf '%%s\\t%%p\\n'; done" % (shlex.quote(rdir), q)
    res = {n: {} for n in names}
    for line in rem.run(script).splitlines():
        if checksum:
            val, path = line[:32], line[34:]
        else:
            val, path = line.split("\t", 1)
        run = path.split("/", 1)[0]
        if run in res:
            res[run][path] = val
    return res


def local_value(path, checksum):
    if not checksum:
        return str(os.path.getsize(path))
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def verify(lroot, files, checksum):
    """None if every Discovery file (path relative to the runs folder) is in the drive's runs
    folder lroot with the same size (and checksum), else why not."""
    missing, differ = 0, 0
    for rel, val in files.items():
        p = os.path.join(lroot, rel)
        if not os.path.isfile(p):
            missing += 1
        elif local_value(p, checksum) != val:
            differ += 1
    if missing or differ:
        return "%d file(s) missing and %d different on the drive" % (missing, differ)
    return None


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


def tail_rows(fn, t_span):
    """Rows (t, Nu_hot, Nu_cold, KE) at the end of nusselt.dat covering at least t_span time units
    (or the whole file), read from the end so large files stay fast."""
    size = os.path.getsize(fn)
    chunk = 1 << 18
    while True:
        with open(fn, "rb") as f:
            f.seek(max(0, size - chunk))
            text = f.read().decode("ascii", "replace")
        lines = text.splitlines()
        if size > chunk:
            lines = lines[1:]                  # first line may be cut
        rows = []
        for line in lines:
            p = line.split()
            if len(p) >= 5 and not line.startswith("#"):
                try:
                    rows.append((float(p[0]), float(p[1]), float(p[2]), float(p[4])))
                except ValueError:
                    pass
        if size <= chunk or (rows and rows[-1][0] - rows[0][0] > t_span):
            return rows
        chunk *= 4


def check_status(lroot, name, reason):
    """None if the drive copy's nusselt.dat agrees with its STATUS file, else why not."""
    rd = os.path.join(lroot, name)
    st = read_keys(os.path.join(rd, "STATUS"))
    if "stabilized" in reason.lower() and "stabilized" not in st.get("reason", "").lower():
        return "STATUS on the drive says '%s', on Discovery '%s'" % (st.get("reason", "none"), reason)
    try:
        t_status = float(st["time"])
    except (KeyError, ValueError):
        return "no time in the STATUS file"
    p = read_keys(os.path.join(rd, name + ".in"))
    if not p:
        p = read_keys(os.path.join(rd, "log", "run.log"))
    try:
        tol = float(p.get("stab_tol", "1e-4")); win = float(p.get("stab_window", "20"))
    except ValueError:
        return "cannot read stab_tol / stab_window from the input"
    insulating = p.get("sidewall_thermal", "conducting").startswith("insul")
    fn = os.path.join(rd, "timeseries", "nusselt.dat")
    if not os.path.isfile(fn):
        return "no timeseries/nusselt.dat"
    rows = tail_rows(fn, win)
    if not rows:
        return "nusselt.dat has no data"
    t_last = rows[-1][0]
    if abs(t_last - t_status) > 1e-4 + 1e-8 * abs(t_status):
        return "nusselt.dat ends at t = %.6g but STATUS says t = %.6g" % (t_last, t_status)
    if "stabilized" not in reason.lower():
        return None
    # the solver's test: rows of the last stab_window time units, going back from the end (stop at a
    # restart overlap, where the time jumps up again)
    win_rows, prev = [], None
    for r in reversed(rows):
        if r[0] < t_last - win or (prev is not None and r[0] > prev):
            break
        win_rows.append(r); prev = r[0]
    if len(win_rows) < 5:
        return "fewer than 5 samples in the last %g time units of nusselt.dat" % win
    nh, nc = rows[-1][1], rows[-1][2]
    m = 0.5 * (abs(nh) + abs(nc))
    rel = max(max(r[1] for r in win_rows) - min(r[1] for r in win_rows),
              max(r[2] for r in win_rows) - min(r[2] for r in win_rows)) / m
    slack = 1e-6 * tol + 1e-9
    if rel > tol + slack:
        return "Nu varies by %.2g (relative) over the last %g time units, more than stab_tol = %g" % (rel, win, tol)
    if insulating and abs(nh - nc) / m > max(tol, 1e-3) + slack:
        return "Nu_hot and Nu_cold differ by %.2g (relative) at the end" % (abs(nh - nc) / m)
    ke = [r[3] for r in win_rows]
    # nusselt.dat prints the kinetic energy with 7 digits (the solver tests the unrounded values),
    # so allow two units of the last digit on top of stab_tol
    if rows[-1][3] >= 1e-14 and (max(ke) - min(ke)) / max(ke[0], 1e-300) > tol + slack + 2e-6:
        return "kinetic energy still changes by %.2g (relative) over the last %g time units" % (
            (max(ke) - min(ke)) / ke[0], win)
    return None


def main():
    ap = argparse.ArgumentParser(description="Remove stabilized runs from Discovery after checking the drive copy",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--host", default="jmhuh@discovery.usc.edu")
    ap.add_argument("--remote", default="/scratch1/jmhuh/rbc3d/runs")
    ap.add_argument("--local", default="/Volumes/Haeil_SSD/simulations/rbc3d/runs")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--also-end-time", action="store_true")
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--checksum", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--batch", type=int, default=25, help=argparse.SUPPRESS)
    a = ap.parse_args()

    if not os.path.isdir(a.local):
        sys.exit("no folder %s: is the external drive plugged in? (or give --local)" % a.local)
    rdir = a.remote.rstrip("/")
    rem = Remote(a.host)
    try:
        print("connecting to %s ..." % a.host, flush=True)
        runs, jobs = remote_inventory(rem, rdir)
        print("%d run directories on Discovery, %d job(s) of yours in the queue" % (len(runs), len(jobs)))

        cand, skipped = [], {}
        for name in sorted(runs):
            reason = runs[name].lower()
            if not NAME.match(name) or (a.only and not any(fnmatch.fnmatch(name, p) for p in a.only)):
                continue
            ok = "stabilized" in reason or (a.also_end_time and reason.startswith("end time"))
            if not ok:
                skipped.setdefault("not stabilized (" + (runs[name] or "no STATUS: running or never started") + ")", []).append(name)
            elif name in jobs:
                skipped.setdefault("a job with this name is queued or running", []).append(name)
            elif not a.copy and not os.path.isdir(os.path.join(a.local, name)):
                skipped.setdefault("not on the drive", []).append(name)
            else:
                cand.append(name)
        print("%d candidate(s) to check" % len(cand))

        verified, failed, nfiles, nbytes = [], {}, {}, {}
        for i in range(0, len(cand), a.batch):
            names = cand[i:i + a.batch]
            if a.copy and not a.dry_run:
                for n in names:
                    r = rem.rsync_from(rdir + "/" + n, a.local.rstrip("/") + "/")
                    if r.returncode != 0:
                        failed[n] = "rsync failed: " + r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else "rsync failed"
            sizes = remote_files(rem, rdir, [n for n in names if n not in failed], False)
            sums = remote_files(rem, rdir, [n for n in names if n not in failed], True) if a.checksum else None
            for n in names:
                if n in failed:
                    continue
                if not sizes[n]:
                    failed[n] = "no files found on Discovery"
                    continue
                why = verify(a.local, sizes[n], False)
                if why is None and sums is not None:
                    why = verify(a.local, sums[n], True)
                if why is None:
                    why = check_status(a.local, n, runs[n])
                if why:
                    failed[n] = why
                else:
                    verified.append(n)
                    nfiles[n] = len(sizes[n]); nbytes[n] = sum(int(v) for v in sizes[n].values())
            print("  checked %d of %d" % (min(i + a.batch, len(cand)), len(cand)), flush=True)

        for why, names in sorted(skipped.items()):
            print("left on Discovery, %s: %d run(s)%s" % (why, len(names), "" if len(names) > 6 else ": " + ", ".join(names)))
        for n, why in sorted(failed.items()):
            print("left on Discovery, check failed: %s (%s)" % (n, why))
        total = sum(nbytes.values())
        print("%d run(s) verified on the drive (%d files, %.1f GB)%s" % (len(verified), sum(nfiles.values()),
              total / 1e9, ": " + ", ".join(verified) if 0 < len(verified) <= 6 else ""))
        if not verified or a.dry_run:
            if a.dry_run and verified:
                print("dry run: nothing deleted")
            return
        if not a.yes:
            ans = input("Delete these %d run directories on Discovery (%s)? [y/N] " % (len(verified), rdir))
            if ans.strip().lower() not in ("y", "yes"):
                print("nothing deleted")
                return

        # record the trial numbers, then delete (in batches, one SSH command each)
        removed = []
        for i in range(0, len(verified), 50):
            names = verified[i:i + 50]
            script = '''cd %s || exit 3
log=../submitted_trials.csv                  # the list lives next to runs/, in rbc3d/
if [ -f submitted_trials.csv ]; then          # left in runs/ by an older version: move it there
  if [ -f "$log" ]; then tail -n +2 submitted_trials.csv >> "$log" && rm -f submitted_trials.csv
  else mv submitted_trials.csv "$log"; fi
fi
[ -f "$log" ] || echo "date,run,seed,job_id" > "$log"
for d in %s; do
  case "$d" in Asp*) ;; *) continue ;; esac
  [ -d "$d" ] || continue
  if ! cut -d, -f2 "$log" | grep -qx -- "$d"; then
    s=$(sed -n 's/^seed *= *\\([0-9]*\\).*/\\1/p' "$d/$d.in" 2>/dev/null | head -1)
    echo "$(date '+%%Y-%%m-%%d %%H:%%M'),$d,$s,archived" >> "$log"
  fi
  rm -rf -- "$d" && echo "REMOVED $d"
done
''' % (shlex.quote(rdir), " ".join(shlex.quote(n) for n in names))
            for line in rem.run(script).splitlines():
                if line.startswith("REMOVED "):
                    removed.append(line[8:])
        logf = log_file(a.local, "archived_runs.csv")
        new = not os.path.exists(logf)
        with open(logf, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["date", "run", "files", "bytes", "check"])
            for n in removed:
                w.writerow([time.strftime("%Y-%m-%d %H:%M"), n, nfiles[n], nbytes[n], "md5+size" if a.checksum else "size"])
        print("removed %d run directories from Discovery; listed in %s" % (len(removed), logf))
        if len(removed) != len(verified):
            print("WARNING: %d verified run(s) were not removed; run the script again" % (len(verified) - len(removed)))
    finally:
        rem.close()


if __name__ == "__main__":
    main()
