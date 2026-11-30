#!/bin/bash
# ---------------------------------------------------------------------------
# Slurm job for the RBC solver on USC CARC Discovery.
#  * No node selection: Slurm places the job on whatever nodes are available.
#  * Hybrid layout: ntasks MPI ranks x cpus-per-task OpenMP threads.
#    Build with MPI first:  make MPI=1   (needs the openmpi module loaded)
#    ranks must be <= min(Nt/2, total Nz); each rank owns a block of theta planes.
#    8 threads per rank fits every node type on main/epyc-64, so Slurm can
#    place the job anywhere.
#  * 10 min before the wall time Slurm sends SIGUSR1; the code writes a
#    checkpoint and exits with code 85. Resubmit this same script by hand:
#    with "restart = auto" the run continues from checkpoints/latest.
# Usage:  sbatch submit.slurm input.in
# ---------------------------------------------------------------------------
#SBATCH --job-name=rbc
#SBATCH --partition=main
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --time=48:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=rbc_%j.out
##SBATCH --account=<your_project_id>     # uncomment and set if required

INPUT=${1:-input.in}
module purge
module load gcc/13.3.0 openmpi/5.0.5 fftw/3.3.10   # check names with: module spider fftw
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores
export OMP_PROC_BIND=close
ulimit -s unlimited

# run in the background so the batch shell can forward SIGUSR1 to the solver
srun --cpu-bind=cores ./rbc "$INPUT" &
PID=$!
trap 'echo "wall-time signal: asking solver to checkpoint"; kill -USR1 $PID' USR1
wait $PID; CODE=$?
if [ $CODE -gt 128 ]; then wait $PID; CODE=$?; fi   # wait again after the trap
case $CODE in
  0)  echo "run finished (see run_dir/STATUS)";;
  85) echo "stopped at wall time; checkpoint saved. Resubmit: sbatch submit.slurm $INPUT";;
  *)  echo "solver exited with code $CODE (see run_dir/log/run.log)";;
esac
exit $CODE
