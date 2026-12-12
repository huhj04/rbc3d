# Convection in thin tubes: Rayleigh–Bénard cells stacked in one cylinder

A 3D finite-difference solver (C, MPI + OpenMP) for convection in a cylinder 20 times taller than wide
(aspect ratio Γ = 0.05), heated from below. The container is divided into **n = 1–10 cells** by
zero-thickness, heat-conducting, no-slip interfaces. Question: how does the strength of convection (**Nu**) depend on the cell shape and
on n, and how does the twisted "tube convection" flow change it?

3,575 runs on USC CARC Discovery so far; some are still running, so the figures show the runs finished by 2026-12-11.

## What is simulated

![one container, n cells](images/grid_cells.png)

*One container at fixed total Ra, divided into n cells (black lines). Hot plate red, cold plate blue.*

## Validation

![rbc vs Nek5000](images/validation.png)

*Single cell, insulating sidewall: rbc (blue) against earlier Nek5000 runs (orange). The onset curves agree
to a 0.7 % shift in Ra; at Ra = 3×10⁸ the difference is 0.3 %.*

## Results

![Nu vs Ra](images/nu_vs_ra.png)

*Nu against the whole-container Ra, colour = n (n = 1: stabilized runs only). Each added cell weakens convection.*

![Nu vs n](images/nu_vs_n.png)

*At Ra = 3×10⁸: Nu = 14.2 or 15.3 (n = 1, two states), 8.7 (2), 4.0 (4), 1.6 (10).*

![critical Ra](images/critical_ra.png)

*Onset of convection: the critical Ra of the whole tube rises from 1.74×10⁸ (n = 1) to about 2–2.5×10⁸
(n = 10); per cell (Ra_c / n⁴) it falls nearly 10⁴-fold.*

![flow states, n = 1](images/states_n1.png)

*One cell: above Ra ≈ 2.83×10⁸ the same Ra gives three different flows (states), with Nu up to 17 % apart.
Grey: trials still spread out where the states branch apart.*

![Nu vs twist](images/twist_n1.png)

*The states differ in how far the circulation twists from bottom to top: tube convection. The lowest
state twists most (up to ≈ 1,500°) and carries the least heat.*

## Scalability

Fixed problem-size (strong) and isogranular (weak) scaling runs, 1–32 MPI ranks and 2–16 OpenMP threads on one
64-core node, are queued on Discovery (`scripts/scaling_study.py`); their figures will be added here.

## Documents

- [docs/SOLVER.md](docs/SOLVER.md): equations, numerics, parallel layout, stopping test
- [docs/BUILD_AND_RUN.md](docs/BUILD_AND_RUN.md): build, run, manage trials, make the figures
