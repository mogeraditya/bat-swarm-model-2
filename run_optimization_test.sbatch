#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1   # only start 1 task via srun because Python multiprocessing starts more tasks internally

#SBATCH --time 24:00:00
#SBATCH -o ./out.%j
#SBATCH -e ./err.%j
#SBATCH -D ./
#SBATCH -J PYTHON_MP
#SBATCH --nodes=1             # request a full node
#SBATCH --ntasks-per-node=1   # only start 1 task via srun because Python multiprocessing starts more tasks internally
#SBATCH --cpus-per-task=72    # assign all the cores to that first task to make room for Python's multiprocessing tasks
#SBATCH --job-name=dynamic_model
#SBATCH --mail-type=ALL
#SBATCH --mail-user=aditya.moger@uni-konstanz.de

set -euo pipefail

# ---------------------------------------------------------------------------
# uv setup (replaces conda)
# ---------------------------------------------------------------------------
# If your cluster provides uv as a module, prefer:
#   module load uv
# Otherwise install it into ~/.local/bin on first use:
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Keep uv's cache off the home quota (node-local scratch)
export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-${USER}"
mkdir -p "$UV_CACHE_DIR"

# Prevent nested BLAS/OpenMP threads inside each worker process
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"

# ---------------------------------------------------------------------------
# Create / sync the environment
# ---------------------------------------------------------------------------
# With pyproject.toml + uv.lock (recommended):
# uv sync --frozen

# If you only have requirements.txt instead, use:
#   uv venv --python 3.12
#   uv pip install -r requirements.txt

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
# --no-sync: the env is already synced above; don't re-sync inside srun
srun uv run --no-sync python ./src/bat-swarm-model/run_simulation/run_simulation_fixed_setup_optima_pol_open_21_12.py -m "$SLURM_CPUS_PER_TASK"
