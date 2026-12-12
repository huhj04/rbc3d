# The rbc solver

`rbc` (version 0.4; 15 files, about 3,700 lines of C) solves the incompressible Navier–Stokes equations with the Boussinesq approximation in a vertical cylinder, optionally split into stacked cells.

## Numerics

| Part | Method |
|---|---|
| Grid | cylindrical (θ, r, z) staggered grid (Verzicco–Orlandi formulation), conservative advection; points clustered toward the plates, the interfaces and the sidewall (tanh stretching) |
| Axis | Fourier filter near r = 0 for the coordinate singularity |
| Time stepping | third-order Runge–Kutta with an incremental pressure projection |
| Diffusion | implicit Crank–Nicolson, ADI with Rai–Moin splitting; time steps up to 40× the explicit diffusive limit |
| Pressure | direct solver: FFT in θ, eigen-decomposition in one direction, tridiagonal solve in the other; one Neumann problem per stacked cell |
| Stacked cells | continuous temperature column through zero-thickness, heat-conducting, no-slip interfaces (optional: solid plates of finite thickness and conductivity) |
| Sidewall | insulating or conducting |

## Parallel layout

- The domain is split into **slabs in θ** across MPI ranks, with OpenMP threads inside each rank.
- Halo exchanges serve the finite-difference stencils. Global transposes serve the pressure solver (which needs whole lines in r or z) and the axis filter.
- At most min(Nt, Nt/2 + 1, Nz) ranks: 17 for the production grid Nt = 32.
- Snapshots and checkpoints are streamed plane by plane through rank 0, so memory stays at a few planes.

## Run control and output

- A run stops by itself when Nu is steady (range of Nu over a time window below `stab_tol`), at `t_end`, after `max_steps`, or 10 minutes before the Slurm wall time (SIGUSR1 → checkpoint → exit code 85).
- Checkpoints are atomic and independent of the decomposition: a run can continue on another number of ranks, or on a refined grid (`scripts/adapt_grid.py`).
- Output: time series (Nu at both plates and over the volume, kinetic energy, per-cell values), vertical xz slices, temperature profiles, 3D snapshots (legacy VTK, optional HDF5/XDMF) for VisIt.

## Validation

See the validation figure in the [README](../README.md#validation).
