#!/usr/bin/env python3
"""Copy runs from the external drive back to Discovery with ONLY the files needed to continue them.

Run this on the Mac.  For every selected run folder that is NOT already on Discovery it sends
    NAME/*.in               the input (extend_runs.py edits it, the solver reads it)
    NAME/STATUS             so extend_runs.py knows why the run stopped
    NAME/timeseries/        the solver APPENDS to these; without them the continued run would start
                            new, short files that copy_runs.sh would later copy over the full ones
    NAME/log/               run.log is appended too
    NAME/checkpoints/ckpt_<newest>/   the newest COMPLETE checkpoint only (meta.txt, fields.bin, stab.bin)
and then makes  checkpoints/latest -> ckpt_<newest>  on Discovery (restart = auto needs it; without
it the solver starts again from t = 0).  Run folders that already exist on Discovery are NOT sent
(even when checkpoints/latest is missing there; extend_runs.py recreates it).  A copy this script
started is marked with NAME/.push_partial until it is complete, so an interrupted copy is redone.
Snapshots, slices, profiles, slurm outputs and older checkpoints stay on the drive: they are not needed to continue (snapshot numbers follow the time,
so the continued run does not overwrite older ones), and copy_runs.sh brings the new files back
without deleting anything.  About 30 MB per run instead of about 600 MB.

Usage (on the Mac):
  python3 scripts/push_runs.py --ra 2.80e8 3.00e8 --dry-run      # list what would be sent
  python3 scripts/push_runs.py --ra 2.80e8 3.00e8                # send them
  python3 scripts/push_runs.py --only 'Asp005_Ra281e8_i_n1-1[0-5]' 'Asp005_Ra29e8_i_n1'
  # repair folders on Discovery that are missing their input/STATUS (list made there):
  python3 scripts/push_runs.py --from-file no_in.txt --resend
Options:
  --ra MIN MAX        whole-container Ra range (from the folder name), both ends included
  --n N               cells (default 1)       --wall i|c|any   sidewall tag (default i)
  --asp A             aspect ratio from the name, e.g. 0.05 (default: any)
  --only PATTERN [..] shell patterns for run names (quote them); combined with the filters above
  --from-file FILE    run names, one per line (e.g. a list made on Discovery); the --ra/--n/--wall/
                      --asp filters are not applied to these, and names missing on the drive are listed
  --local DIR         drive runs folder (default /Volumes/Haeil_SSD/simulations/rbc3d/runs)
  --remote HOST:DIR   default discovery:/scratch1/jmhuh/rbc3d/runs  (a plain path = local test)
  --resend            also send runs that already exist on Discovery (careful: their newer
                      time series would be overwritten by the drive copy; normally leave this off)
  --dry-run           only list what would be sent
After it finishes, continue them on Discovery (from rbc/), e.g.
  python3 scripts/extend_runs.py --also-stabilized --set stab_window=1000 stab_tol=1e-4 --t-end 30000
"""
import argparse, fnmatch, os, re, shlex, shutil, subprocess, sys, tempfile

MARK = ".push_partial"
NAME_RE = re.compile(r"^Asp(\d+)_Ra(\d+)e(\d+)(?:_([ci]))?_n(\d+)(?:-(\d+))?$")


def implied(digits):
    """Folder-name number with an implied decimal point after the first digit: '281' -> 2.81."""
    return float(digits[0] + "." + digits[1:]) if len(digits) > 1 else float(digits)


def parse(name):
    m = NAME_RE.match(name)
    if not m:
        return None
    asp = float("0." + m.group(1)[1:]) if m.group(1).startswith("0") else implied(m.group(1))
    return {"asp": asp, "ra": implied(m.group(2)) * 10 ** int(m.group(3)),
            "wall": m.group(4) or "", "n": int(m.group(5))}


def newest_checkpoint(rd):
    d = os.path.join(rd, "checkpoints")
    if not os.path.isdir(d):
        return None
    good = [x for x in os.listdir(d) if x.startswith("ckpt_")
            and all(os.path.isfile(os.path.join(d, x, f)) and os.path.getsize(os.path.join(d, x, f)) > 0
                    for f in ("meta.txt", "fields.bin", "stab.bin"))]
    return max(good) if good else None


def remote_cmd(remote, script):
    """Run a shell script where the runs live: over ssh for host:dir, locally for a plain path."""
    if ":" in remote:
        host = remote.split(":", 1)[0]
        return subprocess.run(["ssh", host, "bash -s"], input=script, stdout=subprocess.PIPE,
                              universal_newlines=True)
    return subprocess.run(["bash", "-s"], input=script, stdout=subprocess.PIPE, universal_newlines=True)


def main():
    ap = argparse.ArgumentParser(description="Send runs back to Discovery with only the restart files",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--ra", nargs=2, type=float, metavar=("MIN", "MAX"))
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--wall", default="i", choices=["i", "c", "any"])
    ap.add_argument("--asp", type=float)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--from-file")
    ap.add_argument("--local", default="/Volumes/Haeil_SSD/simulations/rbc3d/runs")
    ap.add_argument("--remote", default="discovery:/scratch1/jmhuh/rbc3d/runs")
    ap.add_argument("--resend", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.ra and not a.only and not a.from_file:
        sys.exit("give --ra MIN MAX, --only PATTERN or --from-file FILE (refusing to send every run)")
    if not os.path.isdir(a.local):
        sys.exit("no folder " + a.local + " (is the drive connected?)")
    rdir = a.remote.split(":", 1)[1] if ":" in a.remote else a.remote

    picked = []
    if a.from_file:
        try:
            with open(a.from_file) as f:
                wanted = [l.strip().rstrip("/") for l in f if l.strip() and not l.startswith("#")]
        except OSError as e:
            sys.exit("cannot read %s: %s" % (a.from_file, e))
        wanted = sorted(set(os.path.basename(w) for w in wanted))
        missing = [w for w in wanted if not os.path.isdir(os.path.join(a.local, w))]
        if missing:
            print("%d name(s) from %s are NOT on the drive (nothing to send for them): %s%s"
                  % (len(missing), a.from_file, " ".join(missing[:8]), " ..." if len(missing) > 8 else ""))
        picked = [w for w in wanted if w not in missing
                  and (not a.only or any(fnmatch.fnmatch(w, pat) for pat in a.only))]
    for name in ([] if a.from_file else sorted(os.listdir(a.local))):
        if not os.path.isdir(os.path.join(a.local, name)):
            continue
        p = parse(name)
        if p is None:
            continue
        if a.only and not any(fnmatch.fnmatch(name, pat) for pat in a.only):
            continue
        if a.ra and not (a.ra[0] * (1 - 1e-9) <= p["ra"] <= a.ra[1] * (1 + 1e-9)):
            continue
        if p["n"] != a.n or (a.wall != "any" and p["wall"] != a.wall):
            continue
        if a.asp is not None and abs(p["asp"] - a.asp) > 1e-9:
            continue
        picked.append(name)
    print("%d run folder(s) on the drive match" % len(picked))
    if not picked:
        return

    # a folder on Discovery is a real run unless it holds the marker .push_partial, which this script
    # puts in before copying and removes when the copy is complete (so an interrupted copy is redone)
    r = remote_cmd(a.remote, "cd %s || exit 3\nfor d in */; do d=${d%%/}; "
                   "if [ -e \"$d/%s\" ]; then echo \"P $d\"; else echo \"C $d\"; fi; done\n"
                   % (shlex.quote(rdir), MARK))
    if r.returncode != 0:
        sys.exit("could not list %s (ssh failed?)" % a.remote)
    out = [l.strip() for l in r.stdout.splitlines()]
    there = set(l[2:] for l in out if l.startswith("C "))
    partial = set(l[2:] for l in out if l.startswith("P ")) & set(picked)
    if partial:
        print("%d unfinished earlier copy/copies will be completed: %s" % (len(partial), " ".join(sorted(partial)[:6])))
    if not a.resend:
        already = [x for x in picked if x in there]
        if already:
            print("%d already on Discovery, not sent (--resend to override): %s%s"
                  % (len(already), " ".join(already[:6]), " ..." if len(already) > 6 else ""))
        picked = [x for x in picked if x not in there]

    lines, links, total, skipped = [], [], 0, []
    for name in picked:
        rd = os.path.join(a.local, name)
        ck = newest_checkpoint(rd)
        ins = [x for x in os.listdir(rd) if x.endswith(".in")]
        if ck is None or not ins:
            skipped.append((name, "no complete checkpoint" if ck is None else "no .in file"))
            continue
        items = [os.path.join(name, x) for x in ins]
        for sub in ("STATUS", "timeseries", "log", os.path.join("checkpoints", ck)):
            if os.path.exists(os.path.join(rd, sub)):
                items.append(os.path.join(name, sub))
        for it in items:
            pth = os.path.join(a.local, it)
            if os.path.isdir(pth):
                for root, _, files in os.walk(pth):
                    total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
            else:
                total += os.path.getsize(pth)
        lines += items
        links.append((name, ck))
    if skipped:
        print("%d skipped (only an input, never ran on the drive copy; e.g. still pending when copied): %s%s"
              % (len(skipped), " ".join(n for n, _ in skipped[:4]), " ..." if len(skipped) > 4 else ""))
        for n, why in skipped:
            if why != "no complete checkpoint":
                print("  %s: %s" % (n, why))
    print("%d run(s) to send, %.1f GB before compression" % (len(links), total / 1e9))
    if a.dry_run:
        for name, ck in links:
            print("  %s  (checkpoint %s)" % (name, ck))
        return
    if not links:
        return

    mk = "set -e\n" + "".join("mkdir -p %s && touch %s\n" % (shlex.quote(os.path.join(rdir, n)),
                                shlex.quote(os.path.join(rdir, n, MARK))) for n, _ in links)
    if remote_cmd(a.remote, mk).returncode != 0:
        sys.exit("could not create the run folders on " + a.remote)
    rsync = "/opt/homebrew/bin/rsync" if os.path.exists("/opt/homebrew/bin/rsync") else (shutil.which("rsync") or "rsync")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(lines) + "\n")
        listfile = f.name
    cmd = [rsync, "-a", "-r", "--files-from=" + listfile, "--partial"]
    if ":" in a.remote:
        cmd.append("-z")
    if not rsync.endswith("openrsync"):
        cmd.append("--info=progress2,name1")
    cmd += [a.local.rstrip("/") + "/", a.remote.rstrip("/") + "/"]
    print("running: " + " ".join(shlex.quote(c) for c in cmd))
    code = subprocess.call(cmd)
    os.unlink(listfile)
    if code not in (0, 24):
        sys.exit("rsync stopped with exit code %d; run the same command again to resume "
                 "(each run keeps the marker %s until its copy is complete)" % (code, MARK))

    script = "set -e\n" + "".join(
        "ln -sfn %s %s && rm -f %s\n" % (ck, shlex.quote(os.path.join(rdir, name, "checkpoints", "latest")),
                                          shlex.quote(os.path.join(rdir, name, MARK)))
        for name, ck in links)
    r = remote_cmd(a.remote, script)
    if r.returncode != 0:
        sys.exit("files sent, but making checkpoints/latest failed; extend_runs.py recreates it anyway")
    print("done: %d run(s) on %s with checkpoints/latest set" % (len(links), a.remote))
    print("next, on Discovery (from rbc/):  python3 scripts/extend_runs.py --also-stabilized "
          "--set stab_window=1000 stab_tol=1e-4 --t-end 30000 --dry-run")


if __name__ == "__main__":
    main()
