"""Score the word order pairs with Goldfish models (monolingual LMs, Chang et al. 2024), each on its own language.

For every language of GOLDFISH_MAP (goldfish_map.py) that is in the dataset, every released size of its
Goldfish model (5mb, 10mb, 100mb, 1000mb, full: whichever exist) scores the pairs of that language, as in
word_order.py: a pair is correct if the original sentence is more likely than the swapped one. For the
16 languages without a Goldfish model of their own, the map gives the model of a related language
(direct_match False).

Models are downloaded into the HF cache (HF_HOME, e.g. on scratch), like the other models.

Output, in output_dir/{tier}/ (one folder per size, so jobs for different sizes can run at the same time):
- {lang}.parquet per language (lang, deprel, doc_id, tier, model, sen_logprob, swapped_sen_logprob).
  A run skips languages that already have a file for that size, so it can be resumed.
- timings.csv: seconds per model, for estimate_runtime.
merge_results combines all these files into one dataframe: one row per pair of the dataset, with per
size a column of log P(original) - log P(swapped), NaN where the language has no such model.

Examples (from the repo root):
  python src/eval_lm/goldfish_eval.py --langs nld kin isl --output_dir goldfish_results  # a few languages
  python src/eval_lm/goldfish_eval.py --output_dir goldfish_results --tiers 5mb          # all languages, one size

From a notebook (with ../src on the path):
  from eval_lm.goldfish_eval import estimate_runtime, merge_results
  estimate_runtime("../goldfish_results")
  goldfish = merge_results("../goldfish_results", save_to="../goldfish_results/goldfish.parquet")
"""

import argparse
import os
import sys
import time
from functools import cache
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from eval_lm.goldfish_map import GOLDFISH_MAP
from multiblimp.languages import lang2langcode

TIERS = ["5mb", "10mb", "100mb", "1000mb", "full"]
ORG = "goldfish-models"
DATASET = "jumelet/multiblimp-v2"
TIMINGS = "timings.csv"


@cache
def available_models() -> frozenset[str]:
    """All model ids of the Goldfish organisation on HF."""
    from huggingface_hub import HfApi

    return frozenset(m.id for m in HfApi().list_models(author=ORG))


def goldfish_languages() -> pd.DataFrame:
    """Per language code of GOLDFISH_MAP: its UD name, the Goldfish model without size (e.g.
    goldfish-models/kin_latn), whether that is the language's own model, and its model per size."""
    rows = {}
    for name, info in GOLDFISH_MAP.items():
        base = info["model"].rsplit("_", 1)[0]
        tiers = {tier: f"{base}_{tier}" for tier in TIERS if f"{base}_{tier}" in available_models()}
        rows[lang2langcode(name)] = {"ud_name": name, "base_model": base, "direct_match": info["direct_match"], "tiers": tiers}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("lang")


def dataset_languages(dataset: str = DATASET) -> list[str]:
    """The language codes of the dataset (its data/{lang}.parquet files)."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(dataset, repo_type="dataset", token=os.environ.get("HF_TOKEN"))
    return sorted(f[len("data/"):-len(".parquet")] for f in files if f.startswith("data/"))


def score_model(repo_id: str, pairs: pd.DataFrame, batch_size="auto:4", max_batch_size: int = 512) -> pd.DataFrame:
    """sen_logprob and swapped_sen_logprob of the pairs by one model."""
    import torch
    from lm_eval.models.huggingface import HFLM
    from transformers import PreTrainedTokenizerFast

    from eval_lm.word_order import score_sentences

    # The Goldfish tokenizer_config names AlbertTokenizer, whose constructor fails in newer transformers
    # ("Expected Union[Tuple[str, int], ...] while processing 'special_tokens'"); the generic fast tokenizer
    # loads the same tokenizer.json and gives identical token ids, with [CLS] as BOS.
    tokenizer = PreTrainedTokenizerFast.from_pretrained(repo_id)
    lm = HFLM(pretrained=repo_id, tokenizer=tokenizer, batch_size=batch_size, max_batch_size=max_batch_size,
              softmax_dtype="float32")
    sen2logprob = score_sentences(lm, pairs.sen_str.tolist() + pairs.swapped_sen_str.tolist())
    del lm
    torch.cuda.empty_cache()
    return pd.DataFrame({"sen_logprob": pairs.sen_str.map(sen2logprob).values,
                         "swapped_sen_logprob": pairs.swapped_sen_str.map(sen2logprob).values})


def eval_goldfish(output_dir: str, langs: list[str] | None = None, tiers: list[str] = TIERS, dataset: str = DATASET,
                  batch_size="auto:4", max_batch_size: int = 512) -> None:
    """Score each language (default: all of GOLDFISH_MAP in the dataset) with the given sizes of its Goldfish
    model. Results go to {output_dir}/{tier}/{lang}.parquet, so jobs for different sizes can run at once."""
    from eval_lm.word_order import load_pairs

    goldfish = goldfish_languages()
    in_dataset = set(dataset_languages(dataset))
    langs = langs or sorted(set(goldfish.index) & in_dataset)
    unknown = [lang for lang in langs if lang not in goldfish.index or lang not in in_dataset]
    assert not unknown, f"No Goldfish model or no pairs for {unknown}"

    for i, lang in enumerate(langs, 1):
        models = {tier: model for tier, model in goldfish.loc[lang, "tiers"].items()
                  if tier in tiers and not (Path(output_dir) / tier / f"{lang}.parquet").exists()}
        if not models:
            print(f"[{i}/{len(langs)}] {lang}: nothing to do", flush=True)
            continue
        pairs = load_pairs(dataset, [lang])
        print(f"[{i}/{len(langs)}] {lang}: {len(pairs)} pairs, models {list(models.values())}", flush=True)
        for tier, model in models.items():
            tier_dir = Path(output_dir) / tier
            tier_dir.mkdir(parents=True, exist_ok=True)
            start = time.time()
            scores = score_model(model, pairs, batch_size, max_batch_size)
            seconds = time.time() - start
            correct = (scores.sen_logprob > scores.swapped_sen_logprob).mean()
            print(f"    {tier:6s} accuracy {correct:.3f} ({seconds:.0f}s)", flush=True)
            pairs[["lang", "deprel", "doc_id"]].assign(tier=tier, model=model, **scores).to_parquet(
                tier_dir / f"{lang}.parquet", index=False)
            pd.DataFrame([{"lang": lang, "tier": tier, "model": model, "n_pairs": len(pairs), "seconds": seconds}]).to_csv(
                tier_dir / TIMINGS, mode="a", header=not (tier_dir / TIMINGS).exists(), index=False)


def estimate_runtime(output_dir: str, dataset: str = DATASET) -> pd.DataFrame:
    """Estimated hours to go per size, from the seconds per pair of the models of that size scored so far
    (one job per size can run at the same time)."""
    from huggingface_hub import hf_hub_download

    goldfish = goldfish_languages()
    langs = pd.read_parquet(hf_hub_download(dataset, "all.parquet", repo_type="dataset"), columns=["lang"]).lang
    n_pairs = langs[langs.isin(goldfish.index)].value_counts()
    rows = {}
    for tier in TIERS:
        timings_path = Path(output_dir) / tier / TIMINGS
        if not timings_path.exists():
            continue
        timings = pd.read_csv(timings_path)
        seconds_per_pair = timings.seconds.sum() / timings.n_pairs.sum()
        with_tier = [lang for lang in n_pairs.index if tier in goldfish.loc[lang, "tiers"]]
        todo = [lang for lang in with_tier if not (Path(output_dir) / tier / f"{lang}.parquet").exists()]
        rows[tier] = {"languages done": len(with_tier) - len(todo), "languages to do": len(todo),
                      "seconds per 1000 pairs": round(1000 * seconds_per_pair, 1),
                      "hours to go": round(n_pairs[todo].sum() * seconds_per_pair / 3600, 1)}
    estimate = pd.DataFrame.from_dict(rows, orient="index")
    print(estimate.to_string())
    return estimate


def merge_results(output_dir: str, dataset: str = DATASET, save_to: str | None = None) -> pd.DataFrame:
    """All pairs of the dataset, with per Goldfish size (TIERS) a column of log P(original) - log P(swapped),
    NaN where the language has no such model; plus goldfish_model (without size) and direct_match."""
    from eval_lm.word_order import load_pairs

    scores = pd.concat([pd.read_parquet(p) for p in sorted(Path(output_dir).glob("*/*.parquet"))], ignore_index=True)
    scores["delta"] = scores.sen_logprob - scores.swapped_sen_logprob
    wide = scores.pivot(index=["lang", "deprel", "doc_id"], columns="tier", values="delta")
    wide = wide.reindex(columns=[t for t in TIERS if t in wide.columns]).reset_index()
    wide.columns.name = None
    goldfish = goldfish_languages()[["base_model", "direct_match"]].rename(columns={"base_model": "goldfish_model"})
    merged = (load_pairs(dataset).merge(wide, on=["lang", "deprel", "doc_id"], how="left")
              .merge(goldfish, left_on="lang", right_index=True, how="left"))
    if save_to:
        merged.to_parquet(save_to, index=False)
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", default="goldfish_results")
    parser.add_argument("--langs", nargs="+", default=None, help="Language codes, e.g. nld kin; default: all with a Goldfish model")
    parser.add_argument("--tiers", nargs="+", default=TIERS, choices=TIERS)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--batch_size", default="auto:4")
    parser.add_argument("--max_batch_size", type=int, default=512)
    parser.add_argument("--hf_home", default=None, help="HF_HOME, the cache of the models and the dataset (e.g. on scratch)")
    parser.add_argument("--hf_token", default=None, help="File containing the token, or the token itself")
    args = parser.parse_args()

    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    if args.hf_token:
        os.environ["HF_TOKEN"] = open(args.hf_token).read().strip() if os.path.exists(args.hf_token) else args.hf_token
    eval_goldfish(args.output_dir, args.langs, args.tiers, args.dataset, args.batch_size, args.max_batch_size)


if __name__ == "__main__":
    main()
