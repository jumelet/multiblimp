"""Score the word order pairs with intermediate training checkpoints of a model, for learning dynamics.

The model is OpenEuroLLM's Prelude 9B (openeurollm/prelude-base), whose checkpoints are branches of its HF
repo: stage1-step_{step} every 2,400 steps (~20B tokens) of the main phase, stage2-step_{step} in the
annealing phase (from step 953,312), and the named branches pre-anneal (= stage1-step_0953312), post-anneal
(= stage2-step_1192093, the last step) and main. main is close to, but not the same as, post-anneal.

Each checkpoint scores the subsampled datasets (at most 50 pairs per (lang, deprel) or (lang, phenomenon)):
- jumelet/multiblimp-v2.order-fast: MultiBLiMP 2.Order;
- jumelet/multiblimp-v1-fast: MultiBLiMP 1.0, with its columns renamed to the 2.Order format (deprel is a
  copy of phenomenon).
The sentences of both are scored in one go, as in word_order.py: a pair is correct if the original sentence
is more likely than the swapped one, each conditioned only on BOS. doc_id is the position of a pair in the
full dataset, so the scores merge with those of the full datasets.

Output, in {output_dir}/{model with / replaced by __}/:
- {revision}.parquet per checkpoint (dataset, lang, deprel, doc_id, revision, step, tokens,
  sen_logprob, swapped_sen_logprob). Checkpoints that already have a file are skipped, so a run can be resumed.
- timings.csv: seconds per checkpoint.
merge_results combines them into one dataframe.

A checkpoint takes ~18 GB; it is deleted from the HF cache after scoring, unless --keep_checkpoints.

Running it on the cluster (scripts/word_order/checkpoint_job.sh; from scripts/word_order/, after git pull):
    sbatch -t 4:00:00 checkpoint_job.sh                      # the test checkpoints (TEST_REVISIONS)
    sbatch checkpoint_job.sh --revisions stage1-step_0002400 # specific ones

Without Slurm (from the repo root): python src/eval_lm/checkpoint_eval.py --revisions main --output_dir checkpoint_results
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

MODEL = "openeurollm/prelude-base"
DATASETS = {"v2": "jumelet/multiblimp-v2.order-fast", "v1": "jumelet/multiblimp-v1-fast"}
TEST_REVISIONS = ["stage1-step_0002400", "stage1-step_0004800", "pre-anneal", "post-anneal", "main"]
# Steps of the named branches (main is left out: it is not a checkpoint of the run as such)
NAMED_STEPS = {"pre-anneal": 953312, "post-anneal": 1192093}
TOKENS_PER_STEP = 2048 * 4096  # global batch size x sequence length
TIMINGS = "timings.csv"


def revision_step(revision: str) -> int | None:
    """The training step of a checkpoint branch, None for main."""
    match = re.fullmatch(r"stage\d+-step_(\d+)", revision)
    return int(match.group(1)) if match else NAMED_STEPS.get(revision)


def load_all_pairs(datasets: dict[str, str] = DATASETS) -> pd.DataFrame:
    """The pairs of all datasets, with a dataset column (the keys of datasets)."""
    from eval_lm.word_order import load_pairs

    return pd.concat([load_pairs(repo).assign(dataset=name) for name, repo in datasets.items()], ignore_index=True)


def delete_from_cache(model: str, commit: str) -> None:
    """Remove one revision of the model from the HF cache (blobs shared with other revisions are kept)."""
    from huggingface_hub import scan_cache_dir

    cache = scan_cache_dir()
    hashes = [rev.commit_hash for repo in cache.repos if repo.repo_id == model and repo.repo_type == "model"
              for rev in repo.revisions if rev.commit_hash == commit]
    if hashes:
        strategy = cache.delete_revisions(*hashes)
        print(f"    deleting {commit[:8]} from the cache: {strategy.expected_freed_size_str}", flush=True)
        strategy.execute()


def score_checkpoint(model: str, revision: str, pairs: pd.DataFrame, batch_size="auto:4",
                     max_batch_size: int = 256) -> pd.DataFrame:
    """sen_logprob and swapped_sen_logprob of the pairs by one checkpoint."""
    import torch
    from lm_eval.models.huggingface import HFLM

    from eval_lm.word_order import score_sentences

    lm = HFLM(pretrained=model, revision=revision, batch_size=batch_size, max_batch_size=max_batch_size,
              dtype="bfloat16", softmax_dtype="float32")
    sen2logprob = score_sentences(lm, pairs.sen_str.tolist() + pairs.swapped_sen_str.tolist())
    del lm
    torch.cuda.empty_cache()
    return pd.DataFrame({"sen_logprob": pairs.sen_str.map(sen2logprob).values,
                         "swapped_sen_logprob": pairs.swapped_sen_str.map(sen2logprob).values})


def eval_checkpoints(output_dir: str, revisions: list[str] = TEST_REVISIONS, model: str = MODEL,
                     datasets: dict[str, str] = DATASETS, batch_size="auto:4", max_batch_size: int = 256,
                     keep_checkpoints: bool = False) -> None:
    """Score the pairs of all datasets with each checkpoint (branch) of the model; results go to
    {output_dir}/{model}/{revision}.parquet."""
    from huggingface_hub import HfApi

    model_dir = Path(output_dir) / model.replace("/", "__")
    model_dir.mkdir(parents=True, exist_ok=True)
    todo = [rev for rev in revisions if not (model_dir / f"{rev}.parquet").exists()]
    print(f"{len(revisions) - len(todo)} of {len(revisions)} checkpoints done already; to do: {todo}", flush=True)
    if not todo:
        return

    pairs = load_all_pairs(datasets)
    print(f"Loaded {len(pairs)} pairs: {pairs.dataset.value_counts().to_dict()}", flush=True)
    keys = pairs[["dataset", "lang", "deprel", "doc_id"]]

    for i, revision in enumerate(todo, 1):
        commit = HfApi().model_info(model, revision=revision).sha
        step = revision_step(revision)
        print(f"[{i}/{len(todo)}] {revision} (commit {commit[:8]}, step {step})", flush=True)
        start = time.time()
        scores = keys.assign(revision=revision, step=step,
                             tokens=None if step is None else step * TOKENS_PER_STEP,
                             **score_checkpoint(model, revision, pairs, batch_size, max_batch_size))
        seconds = time.time() - start
        correct = (scores.sen_logprob > scores.swapped_sen_logprob).groupby(scores.dataset).mean()
        print("    accuracy " + ", ".join(f"{name} {acc:.3f}" for name, acc in correct.items())
              + f" ({seconds / 60:.1f} min)", flush=True)
        scores.to_parquet(model_dir / f"{revision}.parquet", index=False)
        pd.DataFrame([{"revision": revision, "commit": commit, "n_pairs": len(pairs), "seconds": seconds}]).to_csv(
            model_dir / TIMINGS, mode="a", header=not (model_dir / TIMINGS).exists(), index=False)
        if not keep_checkpoints:
            delete_from_cache(model, commit)


def merge_results(output_dir: str, model: str = MODEL, save_to: str | None = None) -> pd.DataFrame:
    """The scores of all checkpoints scored so far in one dataframe, with a correct column."""
    paths = sorted((Path(output_dir) / model.replace("/", "__")).glob("*.parquet"))
    scores = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    scores["correct"] = scores.sen_logprob > scores.swapped_sen_logprob
    if save_to:
        scores.to_parquet(save_to, index=False)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--revisions", nargs="+", default=TEST_REVISIONS,
                        help="Branches of the model repo, e.g. stage1-step_0002400 pre-anneal main")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output_dir", default="checkpoint_results")
    parser.add_argument("--batch_size", default="auto:4")
    parser.add_argument("--max_batch_size", type=int, default=256,
                        help="256 as in eval_model.py: the float32 logits of a 256k vocabulary go OOM at 1024")
    parser.add_argument("--keep_checkpoints", action="store_true", help="Keep the checkpoints in the HF cache")
    parser.add_argument("--hf_home", default=None, help="HF_HOME, the cache of the models and the datasets (e.g. on scratch)")
    parser.add_argument("--hf_token", default=None, help="File containing the token, or the token itself")
    args = parser.parse_args()

    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    if args.hf_token:
        os.environ["HF_TOKEN"] = open(args.hf_token).read().strip() if os.path.exists(args.hf_token) else args.hf_token
    eval_checkpoints(args.output_dir, args.revisions, args.model, batch_size=args.batch_size,
                     max_batch_size=args.max_batch_size, keep_checkpoints=args.keep_checkpoints)


if __name__ == "__main__":
    main()
