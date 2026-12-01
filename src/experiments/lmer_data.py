"""
Data for the linear (mixed-effects) models of LM word order accuracy (see lmer.py).

One row per <model, lang, deprel>: accuracy and number of pairs, model properties
(family, log size), language properties (speakers, extinct) and the entropy delta.

Entropy delta: how much the decision tree context fixes the order of a pair, i.e. the
entropy of the pair's order in the language as a whole (DT root) minus its entropy in
the pair's leaf. Both are the binary entropy of "this order vs. any other" with the
same Jeffreys smoothing (`order_entropy`), so for a leaf with entropy ~0 the delta is
~the root entropy. A high delta means the order is only fixed given its context (e.g.
Dutch VS after a fronted adverb); a low delta means it is fixed in the language overall.

Example (from notebooks/):
    import sys; sys.path.append("../src")
    from experiments.lmer_data import build_lang_deprel_df
    df = build_lang_deprel_df("../word_order_v2.19_scores", pair_dir, dt_dir)
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from experiments.speakers import speaker_numbers
from multiblimp.languages import lang2langcode
from word_order.entropy import order_entropy

INSTRUCT_MODELS = {"aya-expanse-8b", "aya-expanse-32b", "tiny-aya-global", "tiny-aya-earth", "tiny-aya-fire", "tiny-aya-water"}
FAMILIES = {"salamandra": "Salamandra", "aya-expanse": "Aya Expanse", "tiny-aya": "Tiny Aya",
            "gemma-3": "Gemma 3", "gemma-4": "Gemma 4", "llama-3": "Llama 3", "llama-4": "Llama 4",
            "qwen3": "Qwen 3", "apertus": "Apertus", "olmo": "OLMo 3", "eurollm": "EuroLLM"}
# Sizes of models whose name doesn't include them, by name prefix
KNOWN_PARAMS_B = {"tiny-aya-": 3.35}


def model_info(model: str) -> dict:
    name = model.split("/")[-1]
    size = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)([mb])(?![a-z])", name, re.I)
    params = float(size.group(1)) / (1000 if size.group(2).lower() == "m" else 1) if size else None
    if params is None:
        params = next((p for prefix, p in KNOWN_PARAMS_B.items() if name.startswith(prefix)), None)
    instruct = bool(re.search(r"-(it|instruct|chat)\b", name, re.I)) or name in INSTRUCT_MODELS
    family = next((fam for prefix, fam in FAMILIES.items() if prefix in name.lower()), name)
    return {"model": model, "family": family, "log_params": np.log10(params), "instruct": instruct}


def pair_entropy_delta(pair_dir: str, dt_dir: str) -> pd.DataFrame:
    """Root entropy, leaf entropy and entropy delta per pair.

    Rows are keyed on (lang, deprel, doc_id) like the LM scores: doc_id is the row
    index within pair_dir/{deprel}/{Language}.parquet. Root order counts come from the
    DT data at dt_dir/{deprel}/{Language}.parquet.
    """
    dfs = []
    for path in tqdm(sorted(Path(pair_dir).glob("*/*.parquet")), desc="Entropy delta"):
        deprel = path.parent.name
        pairs = pd.read_parquet(path, columns=["original_order", "order_strength", "leaf_top1_entropy"])
        root_counts = pd.read_parquet(Path(dt_dir) / deprel / path.name, columns=["deprel_order"]).deprel_order.value_counts()
        n_root = root_counts.sum()
        root_entropy = {order: order_entropy(n, n_root - n) for order, n in root_counts.items()}

        dfs.append(pd.DataFrame({
            "lang": lang2langcode(path.stem),
            "deprel": deprel,
            "doc_id": np.arange(len(pairs)),
            "order_strength": pairs.order_strength.to_numpy(),
            "root_entropy": pairs.original_order.map(root_entropy).to_numpy(),
            "leaf_entropy": pairs.leaf_top1_entropy.to_numpy(),
        }))
    df = pd.concat(dfs, ignore_index=True)
    assert df.root_entropy.notna().all(), "pair order missing from the DT data"
    df["entropy_delta"] = df.root_entropy - df.leaf_entropy
    return df


def load_correct(scores_dir: str, models: list[str] | None = None) -> pd.DataFrame:
    """Per-pair log-prob delta (grammatical minus swapped) and correctness (delta > 0),
    keyed on (lang, deprel, doc_id, model), for all models in scores_dir."""
    dfs = []
    for path in sorted(Path(scores_dir).glob("*.parquet")):
        model = path.stem.replace("__", "/")
        if models is not None and model not in models:
            continue
        df = pd.read_parquet(path)
        dfs.append(pd.DataFrame({
            "lang": df.lang, "deprel": df.deprel, "doc_id": df.doc_id, "model": model,
            "log_prob_delta": df.sen_logprob - df.swapped_sen_logprob,
            "correct": df.sen_logprob > df.swapped_sen_logprob,
        }))
    return pd.concat(dfs, ignore_index=True)


def build_lang_deprel_df(
    scores_dir: str,
    pair_dir: str,
    dt_dir: str,
    base_only: bool = True,
    pair_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per <model, lang, deprel> with accuracy, mean log-prob delta, n_pairs, mean entropy delta,
    model properties (family, log_params) and language properties (log_speakers, extinct).

    Extinct languages get 0 speakers, so log_speakers = log10(1 + speakers) is defined for
    them; use `extinct` alongside it. Living languages without a speaker estimate get NaN.
    Pass precomputed `pair_features` (from pair_entropy_delta) to skip reading the pair files.
    """
    models = [p.stem.replace("__", "/") for p in sorted(Path(scores_dir).glob("*.parquet"))]
    meta = pd.DataFrame([model_info(m) for m in models])
    if base_only:
        meta = meta[~meta.instruct]

    if pair_features is None:
        pair_features = pair_entropy_delta(pair_dir, dt_dir)
    correct = load_correct(scores_dir, set(meta.model))

    df = (
        correct.merge(pair_features, on=["lang", "deprel", "doc_id"], how="left", validate="many_to_one")
        .groupby(["model", "lang", "deprel"])
        .agg(accuracy=("correct", "mean"), log_prob_delta=("log_prob_delta", "mean"), n_pairs=("correct", "size"),
             entropy_delta=("entropy_delta", "mean"), root_entropy=("root_entropy", "mean"))
        .reset_index()
    )
    assert df.entropy_delta.notna().all(), "scores without matching pairs"

    langs = speaker_numbers(sorted(df.lang.unique()))
    langs.loc[langs.extinct, "n_speakers"] = 0
    langs["log_speakers"] = np.log10(1 + langs.n_speakers)

    return (
        df.merge(meta.drop(columns="instruct"), on="model")
        .merge(langs[["log_speakers", "extinct"]], left_on="lang", right_index=True)
    )
