#!/bin/bash
# Make a source tarball without large run data (checkpoints, VTK snapshots, binaries).
cd "$(dirname "$0")/../.." && tar czf rbc_src.tar.gz \
  --exclude='rbc/runs/*/checkpoints' --exclude='rbc/runs/*/snapshots' --exclude='rbc/test_run' \
  --exclude='*.o' --exclude='rbc/rbc' --exclude='rbc/tests/test_units' --exclude='rbc/runs/rs*' --exclude='rbc/rbc_tr' --exclude='rbc/test_par' --exclude='rbc/runs/tr*/checkpoints' rbc
echo "$(pwd)/rbc_src.tar.gz"
