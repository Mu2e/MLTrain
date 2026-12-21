#!/bin/bash
# Activate the Mu2e Python environment for the GNN helix finder training.
# Source this file, do not execute it: source setup_env.sh

source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh
# pyenv is a shell function defined by setupmu2e-art.sh; in non-interactive
# shells it may not be exported, so fall back to sourcing activate directly.
if declare -f pyenv &>/dev/null; then
    pyenv ana 2.7.0
else
    source /cvmfs/mu2e.opensciencegrid.org/env/ana/2.7.0/bin/activate
fi

# Add the project package (gnnhelix) to the Python path
export PYTHONPATH="$(dirname "$(realpath "${BASH_SOURCE[0]}")")/src:${PYTHONPATH}"

# The graphs are small: keep BLAS / OpenMP single threaded (train.py sets its own torch threads)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Environment ready: Python $(python3 --version 2>&1 | cut -d' ' -f2), torch $(python3 -c 'import torch; print(torch.__version__)' 2>/dev/null)"
