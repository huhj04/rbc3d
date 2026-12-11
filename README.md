# Convection in a thin tube: a parallel Rayleigh–Bénard solver

<p align="center"><img src="images/concept.gif" width="300" alt="Tracer particles rising and sinking in a helical path inside a tall heated tube"></p>

Heat a layer of fluid from below and cool it from above, and above a critical temperature difference the fluid starts to move: warm fluid rises, cool fluid sinks, and heat is carried far faster than by conduction alone. This is **Rayleigh–Bénard convection**. This project studies it in a **thin tube, twenty times taller than it is wide**, and asks two questions:

1. How does the heat transport (the Nusselt number, Nu) depend on the aspect ratio of the container? Here the aspect ratio is changed by splitting the same tube into *n* stacked cells.
2. What does **tube convection** look like, the flow that fills such a narrow container, and how does it set Nu?

To answer them I wrote **rbc**, a 3D finite-difference solver in C with MPI + OpenMP, and ran **2,622 simulations** on USC CARC's Discovery cluster. Together they took **561,000 core-hours**.

*Above:* tracer particles carried by a computed flow at Ra = 3×10⁸. Warmer fluid (red) rises and cooler fluid (blue) sinks, winding around the tube as it goes.

---

## Contents
1. [The problem](#1-the-problem)
2. [The solver](#2-the-solver)
3. [Parallel implementation and performance](#3-parallel-implementation-and-performance)
4. [Validation](#4-validation)
5. [Results](#5-results)
6. [How to build and run](#6-how-to-build-and-run)
7. [What is in this repository](#7-what-is-in-this-repository)

---

## 1. The problem

| Quantity | Meaning | Here |
|---|---|---|
| Rayleigh number, Ra | strength of the heating (buoyancy against viscosity and diffusion) | 1.5×10⁸ – 5×10⁸ (conducting wall: up to 2×10⁹) |
| Prandtl number, Pr | viscosity / thermal diffusivity | 0.7 (air) |
| Aspect ratio, Γ | diameter / height of the whole container | 0.05 |
| Nusselt number, Nu | heat flux relative to conduction alone (Nu = 1: no flow) | the result |
| Cells, n | the tube split into n equal cells by thin interfaces | 1 – 10 |

The sidewall is **insulating** in almost all runs: 2,549 runs, against 73 with a conducting wall. The interfaces between stacked cells are infinitely thin, conduct heat and stop the flow (no-slip). Splitting the tube into *n* cells makes each cell *n* times shorter, so a cell's own aspect ratio is 0.05 *n*, and its own Rayleigh number is Ra / *n*⁴. Ra in the figures always refers to the **whole container**.

## 2. The solver

`rbc` (version 0.4; 15 files, about 3,700 lines of C) solves the incompressible Navier–Stokes equations with the Boussinesq approximation in a cylinder.

- **Grid:** cylindrical (θ, r, z) staggered grid (Verzicco–Orlandi formulation), conservative advection. Points cluster toward the plates, the interfaces and the sidewall. A Fourier filter near the axis handles the coordinate singularity. Typical grid: 32 × 16 × 240–528 points.
- **Time stepping:** third-order Runge–Kutta with an incremental pressure projection. Diffusion is treated implicitly (Crank–Nicolson, ADI, Rai–Moin splitting), which allows time steps up to 40× the explicit diffusive limit.
- **Pressure:** direct solver, with an FFT in θ, an eigen-decomposition in one direction and a tridiagonal solve in the other, and one Neumann problem per stacked cell.
- **Stacked cells:** a continuous temperature column through zero-thickness, heat-conducting, no-slip interfaces, or optional solid plates of finite thickness.
- **Run control:** a run stops by itself when Nu is steady (a range test over a time window), at an end time, or 10 minutes before the Slurm wall time. Checkpoints are written atomically and do not depend on the domain decomposition, so a run can continue on a different number of ranks or a refined grid.
- **Output:** time series (Nu at both plates and over the volume, kinetic energy), vertical slices, temperature profiles, and 3D snapshots (VTK, optionally HDF5/XDMF) for VisIt.

## 3. Parallel implementation and performance

**Parallel layout.** The domain is split into slabs in θ across MPI ranks, with OpenMP threads inside each rank. Halo exchanges serve the stencils, and global transposes serve the pressure solver and the axis filter. Snapshots and checkpoints are streamed plane by plane through rank 0, so memory stays at a few planes. Every production run used **4 ranks × 8 threads (32 cores)**, a layout that fits every node type of Discovery's `main` partition, so Slurm can start jobs anywhere.

<p align="center"><img src="images/performance.png" width="820" alt="Wall time per step against grid size; share of time per step; core-hours per number of cells"></p>

*(a)* Average wall time per step for 2,588 runs: total wall time divided by total steps, one dot per run (3 runs above 50 ms lie off the axis), with the line showing the median at each grid size. It rises from 15 ms at 123 k grid points to about 28 ms at 246 k, roughly 0.1 µs per grid point per step on 32 cores. The spread at one grid size most likely comes from runs landing on different node types. *(b)* Where the time goes, from the solver's own timers: 56 % implicit update, 26 % pressure solve, 18 % right-hand side. *(c)* Core-hours per number of cells: n = 1 and 2 took 88 % of the total, because they were run at the most Ra values and for the longest times.

| Totals over all 2,623 logged runs | |
|---|---|
| Time steps | 3.56 billion |
| Wall-clock time | 17,535 hours |
| Compute | 561,110 core-hours |

**Workflow at this scale.** Thousands of runs needed tooling as much as solver speed. Python scripts submit trials with random seeds and suitable grids (`submit_trials.py`). They continue runs that hit their end time or are still drifting (`extend_runs.py --drifting`), and find and repair runs damaged by quota or copy errors (`check_runs.py`). The rest test whether Nu has settled (`check_drift.py`), copy only new data to an external drive, compressing 1.7 TB of slices on the way (`copy_runs.sh`, `clean_drive.py`), and make every figure (`make_figures.py`).

*Not yet done:* a strong-scaling study, the same run on 1–16 ranks. All production runs used one layout, so the logs cannot show scaling.

## 4. Validation

<p align="center"><img src="images/validation.png" width="820" alt="Nu against Ra for rbc and the earlier Nek5000 runs"></p>

- **Onset of convection.** Linear stability theory for an infinitely tall insulating tube predicts onset at Ra = 1.740×10⁸. rbc's runs conduct at 1.73×10⁸ and convect at 1.74×10⁸. In earlier tests the growth rates of the first unstable mode matched theory to 0.5–0.8 %, and the onset in a Γ = 1 cylinder came out at 3,783 against 3,773 from theory (0.3 %).
- **Against an independent code.** *(a)* Near onset, rbc reproduces 33 earlier spectral-element (Nek5000) simulations of the same tube once Ra is shifted by 0.7 %, the size of rbc's grid error on 32 × 16 points. *(b)* At Ra = 3×10⁸ the Nek5000 value (14.22) lies on rbc's lowest flow state (14.18, mean of 13 trials), within 0.3 %. Open circles mark Nek5000 runs that ended still drifting.
- **A standard benchmark.** At Γ = 1/2, Pr = 0.7, Ra = 2×10⁶, rbc gives Nu = 11.03 ± 0.21, against 10.85 from Stevens et al. (2010).

## 5. Results

### From rest to a settled flow

<p align="center"><img src="images/slice_nu.gif" width="620" alt="Vertical slices of temperature and velocity over time next to the Nusselt number"></p>

One run at Ra = 3×10⁸. The fluid conducts until t ≈ 50 (free-fall time units). Then convection sets in, Nu overshoots, and the flow reorganises slowly for thousands of time units. It settles at Nu = 14.17 only after t ≈ 20,000. Left: temperature relative to the average at each height. Middle: vertical velocity. The tube is drawn 4.5× wider than it is.

### The flow is a helix

<p align="center"><img src="images/rotate3d.gif" width="380" alt="Rotating view of a cylinder coloured by vertical velocity and by temperature, showing helical stripes"></p>

The same settled flow on a cylinder at 80 % of the radius, seen from all sides. Up-flow (red, left) and warmer fluid (red, right) wind around the tube in a helix. This is **tube convection**: one large circulation, up one side and down the other, twisted along the tube.

### Heat transport against Ra and the number of cells

<p align="center"><img src="images/nu_vs_ra.png" width="760" alt="Nusselt number against Rayleigh number for 1 to 10 cells"></p>

Every finished run with an insulating wall. Filled dots pass the drift test (below), open dots are still drifting. Above onset Nu climbs steeply, from 1 to about 17 for a single cell. Splitting the tube into more cells lowers Nu at every Ra.

<p align="center"><img src="images/nu_vs_n.png" width="760" alt="Nusselt number against number of cells at four Rayleigh numbers"></p>

At Ra = 3×10⁸, Nu falls from 14.18 for one cell to 8.69 (n = 2), 4.03 (n = 4) and 1.56 (n = 10). Dots are medians of 5 trials (20 for n = 1); bars show the range.

<p align="center"><img src="images/stacked.gif" width="620" alt="Ten tubes split into 1 to 10 cells, temperature over time"></p>

The same tube split into 1 to 10 cells (t = 50 to 1,000). For a few cells, the warm and cool sides line up across the interfaces, as if the tube still convected as one. For many cells, each cell turns over on its own. Each tube has its own colour scale, because convection is much weaker at large n.

<p align="center"><img src="images/onset_vs_n.png" width="700" alt="Onset Rayleigh number for 1 to 10 cells"></p>

**Onset barely moves.** Convection starts between 1.73 and 1.74 ×10⁸ for one cell and between 2.0 and 2.5 ×10⁸ for ten. Each cell of a ten-cell stack is ten times shorter and has a Rayleigh number 10⁴ times smaller, yet the stack destabilises at nearly the same Ra as the whole tube.

### Several flow states at the same Ra

<p align="center"><img src="images/states_twist.png" width="760" alt="Nusselt number of single-cell runs against Ra, coloured by twist"></p>

From Ra ≈ 2.8×10⁸ a single tube can settle into different flows, depending only on the random initial disturbance. At Ra = 3.35×10⁸, 15 trials gave Nu = 13.44 (5 trials), 14.89 (9) and 15.64 (1). The states differ in **twist**, the angle through which the up-flow turns from bottom to top. The lowest-Nu state turns 1,150°, the others 510–710°. Across all runs at Ra 2.95–4×10⁸, Nu falls as the twist grows (correlation −0.52).

### Caveat: slow drift

Many runs stopped on an early, loose steadiness test while the twist was still slowly unwinding or winding up. At Ra 2.75–3×10⁸, Nu typically changed by about 1 between t = 5,000 and t = 20,000. With a strict test (Nu varying by less than 10⁻⁴ over 1,000 time units), 341 of the 2,622 runs are settled. The rest are being continued (`extend_runs.py --drifting`), so the multi-state values above may still move slightly.

## 6. How to build and run

On Discovery (USC CARC):

```bash
module load gcc/13.3.0 openmpi/5.0.5 fftw/3.3.10
make MPI=1            # hybrid MPI + OpenMP  (plain "make" = OpenMP only)
make test             # unit tests: must print "0 failure(s)"
```

A single run, with the hybrid layout set in `scripts/submit.slurm` (4 ranks × 8 threads, signal 10 min before the wall time):

```bash
sbatch scripts/submit.slurm runs/mycase.in
```

A batch of trials: 20 random starts of one tube at Ra = 3×10⁸, with a grid chosen from Ra and the aspect ratio:

```bash
python3 scripts/submit_trials.py runs/template.in 20 --cells 1 --total-ra 3.0e8 \
        --total-aspect 0.05 --set sidewall_thermal=insulating init_tilt=0 --auto-grid
```

Afterwards:

```bash
python3 scripts/check_drift.py --ra 2.75e8 3e8 --n 1 --wall i      # which runs are still drifting
python3 scripts/extend_runs.py --drifting --t-end 60000 --dry-run    # continue only those
python3 scripts/make_figures.py                                      # summary figures
```

Inputs are plain `key = value` files (see `runs/template.in`). A run continues from its last checkpoint whenever `restart = auto`.

## 7. What is in this repository

| Path | Contents |
|---|---|
| `src/` | the solver (C, MPI + OpenMP, FFTW) |
| `scripts/` | job submission, run management, drive and data tools, plotting |
| `images/` | the figures and animations on this page |
| `scripts/make_report_media.py` | the code that makes every figure and animation on this page |

Every figure and animation here was made from the run data by `scripts/make_report_media.py`.

*Acknowledgements:* computing resources by the USC Center for Advanced Research Computing (CARC). The Nek5000 comparison runs are earlier work on the same problem. Course: CSCI 596, Scientific Computing and Visualization.
