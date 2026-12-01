#!/bin/bash
#SBATCH -t 2:00:00
#SBATCH -N 1
#SBATCH -p gpu_h100
#SBATCH --gpus=1

# Scores the word order pairs with all sizes of the Goldfish model of each language
# (src/eval_lm/goldfish_eval.py). Submit from this directory; all arguments are passed on, e.g.
#   sbatch goldfish_job.sh --langs nld kin isl          # a few languages, all sizes: to estimate the run time
#   sbatch -t 12:00:00 goldfish_job.sh --tiers 5mb      # all languages, one size per job; the four jobs
#   sbatch -t 12:00:00 goldfish_job.sh --tiers 10mb     # can run at the same time, as each size has its
#   sbatch -t 12:00:00 goldfish_job.sh --tiers 100mb    # own output folder
#   sbatch -t 12:00:00 goldfish_job.sh --tiers 1000mb full   # a language has either 1000mb or full
# Languages that already have results for a size are skipped, so a job that ran out of time can simply be
# submitted again. Models are cached in HF_HOME on scratch, like the other models.

set -euo pipefail

module purge
module load 2025
module load Python/3.13.1-GCCcore-14.2.0

VENV_DIR="$HOME/venvs/babylm"

echo "starting..."

if ! "$VENV_DIR/bin/python" -c "import torch, transformers, lm_eval, pandas, huggingface_hub" 2>/dev/null; then
    echo "creating venv..."
    rm -rf "$VENV_DIR"
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    python -m pip install --upgrade pip
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
    python -m pip install transformers "lm_eval[hf]" pandas pyarrow
else
    source "$VENV_DIR/bin/activate"
fi
# the Goldfish map's language names are turned into ISO codes with iso639
python -c "import iso639" 2>/dev/null || python -m pip install iso639-lang

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

HF_TOKEN_ARGS=()
if [ -f hf_token.txt ]; then
    HF_TOKEN_ARGS=(--hf_token hf_token.txt)
fi

python ../../src/eval_lm/goldfish_eval.py \
    --output_dir model_results/goldfish \
    --hf_home "/scratch-shared/$USER/hf" \
    "${HF_TOKEN_ARGS[@]}" \
    "$@"
