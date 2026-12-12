# Building and running rbc

## Build (USC CARC Discovery)

```bash
module load gcc/13.3.0 openmpi/5.0.5 fftw/3.3.10
make MPI=1            # hybrid MPI + OpenMP  (plain "make" = OpenMP only)
make test             # unit tests: must print "0 failure(s)"
```

## One run

Inputs are plain `key = value` files (see `runs/template.in`). With `restart = auto` a run continues from its last checkpoint.

```bash
sbatch scripts/submit.slurm runs/mycase.in      # 4 ranks x 8 threads, signal 10 min before the wall time
```

## Many trials

20 random starts of one tube at Ra = 3×10⁸, with a grid chosen from Ra and the aspect ratio:

```bash
python3 scripts/submit_trials.py runs/template.in 20 --cells 1 --total-ra 3.0e8 \
        --total-aspect 0.05 --set sidewall_thermal=insulating init_tilt=0 --auto-grid
```

## Managing runs

| Script | Does |
|---|---|
| `scripts/check_drift.py` | says which runs are still drifting (range of Nu over the last 1000 time units) |
| `scripts/extend_runs.py --drifting --t-end 60000` | continues only the drifting runs, with the strict stop test |
| `scripts/check_runs.py --queued --fix` | finds and repairs damaged runs before they restart |
| `scripts/copy_runs.sh [--no-vtk]` | copies new data from Discovery to the external drive |
| `scripts/clean_drive.py` | compresses slices and removes old checkpoints on the drive |
| `scripts/make_figures.py` | the summary figures of all runs |

## The extra runs of the report

```bash
python3 scripts/scaling_study.py scaling --submit --constraint <node feature>   # scalability study
python3 scripts/scaling_study.py movies --submit                                # fine-frame movie runs
python3 scripts/scaling_study.py collect                                        # -> scaling_results.csv
```

The rotating helix is made in VisIt:

```bash
/Applications/VisIt.app/Contents/Resources/bin/visit -cli -nowin -s scripts/visit_helix_movie.py
```

The README's plots are made by `scripts/make_figures.py` with the pastel ocean-to-coral colours:

```bash
python3 scripts/make_figures.py runs --palette ocean --stabilized-n 1 --out-dir analysis/make_figures_ocean --fig 1 2 3 4 6 7
```

(the validation figure was made separately, from the same runs and the prior Nek5000 data).
