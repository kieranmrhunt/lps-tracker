#!/bin/bash
# Use sbatch with your own account, time and memory options, followed by
# examples/track.slurm /absolute/path/to/config.yml /absolute/path/to/new-output
set -euo pipefail
: "${1:?Pass the inspected configuration path}"
: "${2:?Pass a new output directory}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
lps plan "$1"
lps track "$1" --output "$2"
lps verify "$2"
