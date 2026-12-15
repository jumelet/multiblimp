#!/bin/bash
#SBATCH -t 4:00:00
#SBATCH -N 1
#SBATCH -p gpu_h100
#SBATCH --gpus=1

# Scores the subsampled word order pairs (MultiBLiMP 2.Order and 1.0) with intermediate training
# checkpoints of a model (src/eval_lm/checkpoint_eval.py; default openeurollm/prelude-base).
# Submit from this directory; all arguments are passed on, e.g.
#   sbatch checkpoint_job.sh                                          # the test checkpoints
#   sbatch -t 12:00:00 checkpoint_job.sh --revisions stage1-step_0007200 stage1-step_0009600
# Checkpoints that already have results are skipped, so a job that ran out of time can simply be
# submitted again. Each checkpoint (~18 GB) is downloaded into HF_HOME on scratch and deleted after scoring.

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

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

HF_TOKEN_ARGS=()
if [ -f hf_token.txt ]; then
    HF_TOKEN_ARGS=(--hf_token hf_token.txt)
fi

python ../../src/eval_lm/checkpoint_eval.py \
    --output_dir model_results/checkpoints \
    --hf_home "/scratch-shared/$USER/hf" \
    "${HF_TOKEN_ARGS[@]}" \
    "$@"
