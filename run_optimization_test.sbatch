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

# --- uv ---------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-${USER}"
mkdir -p "$UV_CACHE_DIR"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"

# --- environment ------------------------------------------------------------
# Option A: requirements.txt (no pyproject.toml)
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate

# Option B: project with pyproject.toml + uv.lock
# uv sync --frozen
# source .venv/bin/activate

# --- run --------------------------------------------------------------------
# NOTE: do NOT pass "-m 128". "-m" is Hydra's multirun flag and "128" is not a
# valid override, which is what caused LexerNoViableAltException.
srun python ./src/bat-swarm-model/run_simulation/run_simulation_fixed_setup_optima_pol_open_21_12.py