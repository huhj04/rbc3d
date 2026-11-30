#!/usr/bin/env python3
"""Create and submit several trials of one case: same parameters, a different random seed and a
different run directory for each trial.

For every new trial the script
  1. picks the next free trial number of the case (NAME, NAME-2, NAME-3, ...),
  2. makes the directory  RUNS/NAME-<k>/  and writes  RUNS/NAME-<k>/NAME-<k>.in  there: a copy
     of the template with a new random  seed  and  run_dir = <absolute path of RUNS/NAME-<k>>,
  3. submits it:  sbatch --job-name=NAME-<k> --output=runs/NAME-<k>/slurm_%j.out
                         scripts/submit.slurm runs/NAME-<k>/NAME-<k>.in

NAME is built from the parameters, in the convention plot_nu_summary.py reads:
  Asp<container aspect>_Ra<total Ra>_<c|i>_n<cells>      e.g. Asp005_Ra3e8_i_n1
(aspect and Ra of the whole container, decimal point implied after the first digit; c =
conducting, i = insulating sidewall).  Existing trials are never touched: if Asp005_Ra3e8_i_n1
to -5 exist, "3 trials" creates -6, -7 and -8.

Trial numbers are never used twice, even after run directories are deleted (for example once
they are backed up): every trial is listed in  <runs-dir>/submitted_trials.csv , and new trials
continue after the highest number found in the directories OR in that list.  Each time the
script runs it also adds to the list every run directory it finds that is not in it yet (runs
made by hand or before this feature), so run it once -- "TEMPLATE.in 0" creates nothing and
only updates the list -- before deleting old runs.  Do not delete submitted_trials.csv.

Usage (from rbc/):
  python3 scripts/submit_trials.py TEMPLATE.in N [options]
Examples:
  python3 scripts/submit_trials.py runs/template.in 5                  # 5 trials of the template's case
  python3 scripts/submit_trials.py runs/template.in 5 --set Ra=3e8 sidewall_thermal=insulating
  python3 scripts/submit_trials.py runs/template.in 5 --set Ra=4e8 --auto-grid     # grid from suggest_grid.py
  python3 scripts/submit_trials.py runs/template.in 5 --cells 3 --total-ra 2.75e8 --total-aspect 0.05 \
          --set sidewall_thermal=insulating --auto-grid       # whole-container values, 3 cells
  python3 scripts/submit_trials.py runs/template.in 3 --set Ra=4e8 Nz_cell=352 --dry-run
  python3 scripts/submit_trials.py runs/Asp005_Ra3e8_i_n1/Asp005_Ra3e8_i_n1.in 5   # 5 more of an existing case
Options:
  --set KEY=VALUE [...]   change input keys for these trials (the keys of the .in file; Ra and
                          aspect_ratio are per cell there, as always)
  --cells N               number of cells in the stack (the same as --set n_cells=N)
  --total-ra RA           Rayleigh number of the WHOLE container (the one in the folder name);
                          the script writes  Ra = RA / n^4  into the input (n = number of cells)
  --total-aspect A        aspect ratio of the WHOLE container (the one in the folder name);
                          the script writes  aspect_ratio = A x n  into the input
                          (n comes from --cells, else from --set n_cells, else from the template;
                          do not give the same quantity in --set as well)
  --auto-grid             set Nt, Nr, Nz_cell, z_cluster and r_cluster to the grid that
                          scripts/suggest_grid.py recommends for these trials' Ra, Pr and
                          aspect_ratio (after --set).  A grid key given in --set keeps your
                          value.  Without --auto-grid the template's grid is copied unchanged.
  --name NAME             use this case name instead of building it from the parameters
  --runs-dir DIR          where the run directories go.  Default: /scratch1/$USER/rbc3d/runs if
                          that folder exists (scratch1 has a 10 TB quota; home1 only 100 GB),
                          else runs; the environment variable RBC_RUNS overrides both
  --slurm FILE            job script (default scripts/submit.slurm)
  --sbatch-args="..."     extra sbatch options; write it with the = sign, e.g.
                          --sbatch-args="--time=24:00:00 --partition=epyc-64"
  --seeds S [S ...]       use these seeds instead of random ones (one per trial)
  --no-submit             create the directories and input files but do not call sbatch
  --dry-run               only print what would be done
  --ignore-log            number the trials from the existing directories only, as if
                          submitted_trials.csv did not exist (to reuse a deleted trial's number)
N = 0 creates nothing: it only adds the existing run directories to submitted_trials.csv.
A table of the new trials (name, seed, job id) is appended to  submitted_trials.csv  in the folder
that holds the runs folder (rbc3d/); a list left inside runs/ by an older version is moved there.
"""
import argparse, ast, csv, os, random, re, shlex, subprocess, sys, time


def default_runs_dir():
    """The runs folder: $RBC_RUNS if set; else /scratch1/<user>/rbc3d/runs if that folder exists
    (runs live on scratch1, which has a 10 TB quota, instead of the 100 GB home1); else runs."""
    env = os.environ.get("RBC_RUNS")
    if env:
        return env
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    s = os.path.join("/scratch1", user, "rbc3d", "runs")
    return s if user and os.path.isdir(s) else "runs"

GRID_KEYS = ("Nt", "Nr", "Nz_cell", "z_cluster", "r_cluster")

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


def load_suggest():
    """The suggest() function of scripts/suggest_grid.py.  That file runs its command line when
    imported, so only its imports, functions and constants are taken from it."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "suggest_grid.py")
    if not os.path.isfile(path):
        sys.exit(f"--auto-grid needs {path}")
    tree = ast.parse(open(path).read())
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))
            or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets))]
    ns = {}
    try:
        exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
        return ns["suggest"]
    except Exception as e:                     # numpy missing, or suggest_grid.py changed
        sys.exit(f"--auto-grid could not load suggest() from {path}: {e}")


def auto_grid(text, keys, explicit):
    """Input text with the recommended grid; keys named in --set (explicit) keep their value."""
    for k in ("Nz_cell",) + tuple(k for k in keys if k.startswith("fluid_")):
        if "," in keys.get(k, ""):
            sys.exit(f"--auto-grid handles one grid for all cells only ({k} is a per-cell list); set the grid with --set")
    try:
        ra, pr, g = float(keys["Ra"]), float(keys.get("Pr", "0.7")), float(keys["aspect_ratio"])
    except (KeyError, ValueError) as e:
        sys.exit(f"--auto-grid needs Ra, Pr and aspect_ratio in the input: {e}")
    s = load_suggest()(ra, pr, g)
    new = {"Nt": s["Nt"], "Nr": s["Nr"], "Nz_cell": s["Nz"], "z_cluster": f"{s['zc']:g}", "r_cluster": f"{s['rc']:g}"}
    parts = []
    for k in GRID_KEYS:
        if k in explicit:
            parts.append(f"{k} = {keys.get(k)} (from --set)")
            continue
        old = keys.get(k)
        text = set_key(text, k, new[k])
        parts.append(f"{k} = {new[k]}" + ("" if str(old) == str(new[k]) else f" (template: {old})"))
    print(f"auto-grid for Ra = {ra:g}, Pr = {pr:g}, aspect_ratio = {g:g} (per cell): " + ", ".join(parts))
    try:
        if float(keys.get("refine", "1")) != 1:
            print(f"WARNING: refine = {keys['refine']} multiplies this grid in every direction")
    except ValueError:
        pass
    return text


def grid_of(keys):
    return tuple(str(keys.get(k)) for k in GRID_KEYS)


def read_keys(text):
    out = {}
    for line in text.splitlines():
        s = line.split("#")[0]
        if "=" in s:
            k, v = s.split("=", 1)
            out.setdefault(k.strip(), v.strip())
    return out


def set_key(text, key, value):
    """Replace 'key = old   # comment' by 'key = value   # comment'; append the key if missing."""
    pat = re.compile(r"^(\s*" + re.escape(key) + r"\s*=\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
    if pat.search(text):
        return pat.sub(lambda m: m.group(1) + str(value) + m.group(3), text, count=1)
    return text.rstrip("\n") + f"\n{key} = {value}\n"


def digits(x, what):
    """Number without its decimal point, the first digit being the integer part (0.05 -> 005)."""
    if not 0 <= x < 10:
        sys.exit(f"cannot write {what} = {x:g} in the name convention (need 0 <= value < 10); use --name")
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s.replace(".", "")


def ra_digits(ra):
    mant, ex = f"{ra:.6e}".split("e")
    mant = mant.rstrip("0").rstrip(".").replace(".", "")
    return f"{mant}e{int(ex)}"


def case_name(keys):
    try:
        n = int(float(keys.get("n_cells", "1")))
        ra = float(keys["Ra"]) * n ** 4
        asp = float(keys["aspect_ratio"]) / n
    except (KeyError, ValueError) as e:
        sys.exit(f"cannot build the case name: {e}; use --name")
    wall = {"conducting": "c", "insulating": "i"}.get(keys.get("sidewall_thermal", "conducting"))
    if wall is None:
        sys.exit(f"unknown sidewall_thermal = {keys.get('sidewall_thermal')}; use --name")
    return f"Asp{digits(asp, 'aspect ratio')}_Ra{ra_digits(ra)}_{wall}_n{n}"


LOG_NAME = "submitted_trials.csv"
LOG_HEAD = ["date", "run", "seed", "job_id"]


def read_log(runs_dir):
    """{run name: seed} of every trial listed in submitted_trials.csv."""
    out = {}
    # the list lives next to the runs folder (rbc3d/); older versions kept it inside runs/
    for fn in (os.path.join(top_dir(runs_dir), LOG_NAME), os.path.join(runs_dir, LOG_NAME)):
        try:
            with open(fn, newline="") as f:
                for row in csv.reader(f):
                    if len(row) >= 2 and row[1] != "run":
                        out.setdefault(row[1].strip(), row[2].strip() if len(row) > 2 else "")
        except OSError:
            pass
    return out


def append_log(runs_dir, rows):
    logf = log_file(runs_dir, LOG_NAME)
    new = not os.path.exists(logf)
    with open(logf, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_HEAD)
        w.writerows(rows)
    return logf


def register_existing(runs_dir, write):
    """List in submitted_trials.csv every run directory (one that holds NAME/NAME.in) that is not
    there yet, so its trial number stays taken after the directory is deleted."""
    if not os.path.isdir(runs_dir):
        return 0
    logged = read_log(runs_dir)
    rows = []
    for d in sorted(os.listdir(runs_dir)):
        f = os.path.join(runs_dir, d, d + ".in")
        if d not in logged and os.path.isfile(f):
            rows.append([time.strftime("%Y-%m-%d %H:%M"), d, read_keys(open(f).read()).get("seed", ""),
                         "found in the runs folder"])
    if rows and write:
        append_log(runs_dir, rows)
    return len(rows)


def existing_trials(runs_dir, name, use_log=True):
    """Trial numbers already taken (NAME = 1, NAME-k = k) and the seeds they used: the run
    directories that exist, plus the trials listed in submitted_trials.csv (their directories
    may have been deleted).  Returns (numbers on disk, numbers only in the list, seeds)."""
    disk, seeds = [], set()
    pat = re.compile(r"^" + re.escape(name) + r"(?:-(\d+))?$")
    if os.path.isdir(runs_dir):
        for d in os.listdir(runs_dir):
            m = pat.match(d)
            if m and os.path.isdir(os.path.join(runs_dir, d)):
                disk.append(int(m.group(1) or 1))
                f = os.path.join(runs_dir, d, d + ".in")
                if os.path.exists(f):
                    seeds.add(read_keys(open(f).read()).get("seed"))
    gone = []
    if use_log:
        for run, seed in read_log(runs_dir).items():
            m = pat.match(run)
            if m:
                k = int(m.group(1) or 1)
                if k not in disk:
                    gone.append(k)
                if seed:
                    seeds.add(seed)
    return disk, gone, seeds


def main():
    ap = argparse.ArgumentParser(description="Submit several trials of one case",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("template")
    ap.add_argument("n", type=int, help="number of new trials")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--cells", type=int)
    ap.add_argument("--total-ra", type=float)
    ap.add_argument("--total-aspect", type=float)
    ap.add_argument("--auto-grid", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--runs-dir", default=default_runs_dir())
    ap.add_argument("--slurm", default="scripts/submit.slurm")
    ap.add_argument("--sbatch-args", default="")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ignore-log", action="store_true")
    a = ap.parse_args()

    if a.n < 0:
        sys.exit("N must be 0 or more")
    if not os.path.isfile(a.template):
        sys.exit(f"no template file {a.template}")
    if a.seeds and len(a.seeds) != a.n:
        sys.exit(f"--seeds needs exactly {a.n} values")
    submit = not (a.no_submit or a.dry_run)
    if submit and not os.path.isfile(a.slurm):
        sys.exit(f"no job script {a.slurm} (run this from rbc/, or give --slurm)")
    if submit and not os.path.isfile("rbc"):
        print("WARNING: no ./rbc executable here; the job script starts ./rbc from this directory")

    text = open(a.template).read()
    explicit = set()
    for kv in a.set:
        if "=" not in kv:
            sys.exit(f"--set needs KEY=VALUE, got '{kv}'")
        k, v = kv.split("=", 1)
        text = set_key(text, k.strip(), v.strip())
        explicit.add(k.strip())
    # whole-container values -> the per-cell values of the input file
    for opt, key in (("--cells", "n_cells"), ("--total-ra", "Ra"), ("--total-aspect", "aspect_ratio")):
        if getattr(a, opt[2:].replace("-", "_")) is not None and key in explicit:
            sys.exit(f"give {key} either with {opt} or in --set, not both")
    if a.cells is not None:
        if a.cells < 1:
            sys.exit("--cells must be 1 or more")
        text = set_key(text, "n_cells", a.cells)
    if a.total_ra is not None or a.total_aspect is not None:
        try:
            n = int(float(read_keys(text).get("n_cells", "1")))
        except ValueError:
            sys.exit("cannot read n_cells from the input; give --cells")
        parts = [f"{n} cell(s)"]
        if a.total_ra is not None:
            if a.total_ra <= 0:
                sys.exit("--total-ra must be positive")
            text = set_key(text, "Ra", f"{a.total_ra / n ** 4:.12g}")
            parts.append(f"total Ra {a.total_ra:g} -> Ra = {a.total_ra / n ** 4:.12g} per cell")
        if a.total_aspect is not None:
            if a.total_aspect <= 0:
                sys.exit("--total-aspect must be positive")
            text = set_key(text, "aspect_ratio", f"{a.total_aspect * n:.12g}")
            parts.append(f"container aspect ratio {a.total_aspect:g} -> aspect_ratio = {a.total_aspect * n:.12g} per cell")
        print("whole-container values: " + "; ".join(parts))
    keys = read_keys(text)
    if a.auto_grid:
        text = auto_grid(text, keys, explicit)
        keys = read_keys(text)
    name = a.name or case_name(keys)
    found = register_existing(a.runs_dir, write=not a.dry_run)
    if found:
        print(f"{found} existing run folder(s) " + ("would be " if a.dry_run else "") + f"added to {os.path.join(top_dir(a.runs_dir), LOG_NAME)}")
    nums, gone, used = existing_trials(a.runs_dir, name, use_log=not a.ignore_log)
    first = max(nums + gone) + 1 if nums + gone else 1
    # warn when the new trials would not use the same grid as the trials that exist
    for k in sorted(nums):
        d = name if k == 1 else f"{name}-{k}"
        f = os.path.join(a.runs_dir, d, d + ".in")
        if os.path.exists(f):
            old = grid_of(read_keys(open(f).read()))
            if old != grid_of(keys):
                print(f"WARNING: existing trial {d} uses a different grid: "
                      + ", ".join(f"{g} = {o}" for g, o in zip(GRID_KEYS, old))
                      + "; new trials: " + ", ".join(f"{g} = {n}" for g, n in zip(GRID_KEYS, grid_of(keys))))
            break
    rng = random.SystemRandom()

    print(f"runs folder: {os.path.realpath(a.runs_dir)}")
    have = f"case {name}: {len(nums)} trial folder(s) exist" \
        + (f", {len(gone)} more listed in {LOG_NAME} (folders deleted)" if gone else "")
    if a.n == 0:
        print(have + f"; the next new trial would be number {first}")
        return
    print(have + f"; creating trial(s) {first} to {first + a.n - 1}" + ("  [dry run]" if a.dry_run else ""))
    rows = []
    for i in range(a.n):
        k = first + i
        tname = name if k == 1 else f"{name}-{k}"
        if a.seeds:
            seed = a.seeds[i]
        else:
            seed = rng.randrange(1, 100000)
            while str(seed) in used:
                seed = rng.randrange(1, 100000)
        used.add(str(seed))
        rd = os.path.join(a.runs_dir, tname)
        inp = os.path.join(rd, tname + ".in")
        t = set_key(set_key(text, "seed", seed), "run_dir", os.path.realpath(rd))   # links resolved
        cmd = ["sbatch", f"--job-name={tname}", f"--output={os.path.join(rd, 'slurm_%j.out')}"] \
            + shlex.split(a.sbatch_args) + [a.slurm, inp]
        job = ""
        if a.dry_run:
            print(f"  {tname}: seed {seed}; would write {inp}; would run: {' '.join(cmd)}")
            continue
        os.makedirs(rd)                      # fails if it exists: never overwrite a run
        with open(inp, "w") as f:
            f.write(t)
        if submit:
            try:                             # written for Python 3.6 (no capture_output / text)
                r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                code, out, err = r.returncode, r.stdout, r.stderr
            except OSError as e:             # sbatch not found
                code, out, err = 1, "", str(e)
            if code != 0:
                print(f"  {tname}: seed {seed}; input written, but sbatch failed: {err.strip()}")
                print("  stopping; submit the remaining input files by hand or fix the problem and rerun")
                rows.append([time.strftime("%Y-%m-%d %H:%M"), tname, seed, "sbatch failed"])
                break
            m = re.search(r"(\d+)\s*$", out.strip())
            job = m.group(1) if m else out.strip()
            print(f"  {tname}: seed {seed}; job {job}")
        else:
            print(f"  {tname}: seed {seed}; wrote {inp} (not submitted)")
        rows.append([time.strftime("%Y-%m-%d %H:%M"), tname, seed, job or "not submitted"])
    if rows:
        logf = append_log(a.runs_dir, rows)
        print(f"listed in {logf}")
        if not submit:
            print("submit later with, for example:")
            print(f"  sbatch --job-name={rows[0][1]} --output={os.path.join(a.runs_dir, rows[0][1], 'slurm_%j.out')} "
                  f"{a.slurm} {os.path.join(a.runs_dir, rows[0][1], rows[0][1] + '.in')}")


if __name__ == "__main__":
    main()
