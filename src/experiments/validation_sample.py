"""Sample of minimal pairs of one language for a human validation study.

One random pair per leaf of each deprel's DT, among the pairs of at most max_len tokens.

From a notebook (with ../src on the path):
  from experiments.validation_sample import validation_sample
  sample = validation_sample("/path/to/WORD_ORDER/final_pairs", "Dutch")
"""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.deprel_counts import DEPREL_GROUPS

COLUMNS = ["sen", "sen_len", "sen_str", "swapped_sen_str", "original_order", "swap_order", "order_strength",
           "leaf_id", "leaf_rule", "treebank", "sent_id", "original_child_id", "original_head_id"]


def validation_sample(pair_dir, lang: str, max_len: int = 25, seed: int = 0) -> pd.DataFrame:
    """One random pair per (deprel, leaf) of lang, from pairs with at most max_len tokens.

    lang is the file name in pair_dir/{deprel}/{lang}.parquet (e.g. "Dutch"). Sentence length counts
    UD tokens, punctuation included. A leaf is identified by (order_strength, leaf_id), as pairs from
    the lexical DT (lexical_strict) come from another tree than the strict and near_strict ones.
    Each deprel gets its own random generator (seeded by seed and the deprel), so the sample of one
    deprel doesn't change when others are added or removed.

    Returns one row per sampled pair, sorted by deprel type, deprel and leaf size, with columns:
    group, deprel, leaf_id, order_strength, leaf_n_pairs (pairs of the leaf within max_len), sen_str,
    swapped_sen_str, original_order, swap_order, child_form, head_form, leaf_rule, treebank, sent_id.
    """
    deprel2group = {d: g for g, ds in DEPREL_GROUPS.items() for d in ds}
    rows = []
    for path in sorted(Path(pair_dir).glob(f"*/{lang}.parquet")):
        deprel = path.parent.name
        pairs = pd.read_parquet(path, columns=COLUMNS)
        pairs = pairs[pairs.sen_len <= max_len]
        if pairs.empty:
            continue
        rng = np.random.default_rng([seed, *deprel.encode()])
        for (strength, leaf_id), leaf in pairs.groupby(["order_strength", "leaf_id"]):
            row = leaf.iloc[rng.integers(len(leaf))]
            rows.append({
                "group": deprel2group.get(deprel, "Other"),
                "deprel": deprel,
                "leaf_id": leaf_id,
                "order_strength": strength,
                "leaf_n_pairs": len(leaf),
                "sen_str": row.sen_str,
                "swapped_sen_str": row.swapped_sen_str,
                "original_order": row.original_order,
                "swap_order": row.swap_order,
                # token ids are 1-based
                "child_form": row.sen[row.original_child_id - 1],
                "head_form": row.sen[row.original_head_id - 1],
                "leaf_rule": row.leaf_rule,
                "treebank": row.treebank,
                "sent_id": row.sent_id,
            })
    sample = pd.DataFrame(rows)
    if sample.empty:
        return sample
    group_order = {g: i for i, g in enumerate([*DEPREL_GROUPS, "Other"])}
    return (sample.sort_values(["group", "deprel", "leaf_n_pairs"], ascending=[True, True, False],
                               key=lambda c: c.map(group_order) if c.name == "group" else c)
            .reset_index(drop=True))
