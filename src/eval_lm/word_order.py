"""Score the word-order pairs dataset (see word_order/huggingface.py) with an LM.

Uses the batched loglikelihood of lm-eval's HF model directly, rather than
lm-eval tasks: with one task per (lang, deprel) split, building the tasks
takes far longer than the scoring itself.

Each sentence is scored by its log-probability conditioned only on BOS/EOT, and
a pair counts as correct if the original sentence is more likely than the
swapped one. Scores are stored per pair as (lang, deprel, doc_id, sen_logprob,
swapped_sen_logprob), where doc_id is the position of the pair within its
(lang, deprel) in the dataset files (see word_order/huggingface.py), so the scores
can be merged back onto the full pair data on (lang, deprel, doc_id).

HF_HOME must be set before importing this module, as it imports transformers.
"""

import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM
from tqdm import tqdm


def download_pairs(dataset: str, langs: list[str] | None = None) -> str:
    """Download the data/{lang}.parquet files of the given languages, or the single
    all.parquet if langs is None, of the current revision of the dataset into the HF cache
    (only the files not there yet), and return the local snapshot folder.

    Few parallel downloads: many jobs downloading at once with many workers get
    rate-limited by HF."""
    patterns = [f"data/{lang}.parquet" for lang in langs] if langs else ["all.parquet"]
    return snapshot_download(
        dataset,
        repo_type="dataset",
        allow_patterns=patterns,
        max_workers=4,
        token=os.environ.get("HF_TOKEN"),
    )


def load_pairs(dataset: str, langs: list[str] | None = None) -> pd.DataFrame:
    """Download the pair files of the dataset (see download_pairs) and concatenate them.

    doc_id is the position of a pair within its (lang, deprel) in the full dataset, in both
    data/{lang}.parquet and all.parquet, which keep the pairs of a (lang, deprel) in the same
    order. A subsample of it (e.g. multiblimp-v2.order-fast) stores the doc_id of each pair in
    the full dataset as a column, which is kept, so its scores merge with those of the full one."""
    local_dir = Path(download_pairs(dataset, langs))
    paths = [local_dir / f"data/{lang}.parquet" for lang in sorted(langs)] if langs else [local_dir / "all.parquet"]

    columns = ["sen_str", "swapped_sen_str", "lang", "deprel"]
    if "doc_id" in pq.read_schema(paths[0]).names:
        columns.append("doc_id")
    pairs = pd.concat([pd.read_parquet(path, columns=columns) for path in tqdm(paths)], ignore_index=True)
    if "doc_id" not in pairs:
        pairs["doc_id"] = pairs.groupby(["lang", "deprel"], sort=False).cumcount()
    return pairs


def score_sentences(lm: HFLM, sentences: list[str]) -> dict[str, float]:
    """Log-probability of each unique sentence, conditioned only on BOS/EOT."""
    unique_sentences = list(dict.fromkeys(sentences))
    requests = [
        Instance(request_type="loglikelihood", doc={}, arguments=("", sen), idx=0)
        for sen in unique_sentences
    ]
    logprobs = [logprob for logprob, _ in lm.loglikelihood(requests)]

    return dict(zip(unique_sentences, logprobs))


def eval_lm(
    model: str,
    dataset: str,
    output_dir: str,
    langs: list[str] | None = None,
    batch_size: int | str = "auto:8",
    max_batch_size: int = 1024,
    dtype: str = "auto",
    parallelize: bool | None = None,
) -> pd.DataFrame:
    """Score all pairs of the dataset with the model, and save the scores to
    {output_dir}/{model with / replaced by __}.parquet.

    With parallelize, the model is split over all visible GPUs, for models that
    do not fit on a single one; by default it is used when there is more than one GPU.
    """
    pairs = load_pairs(dataset, langs)
    print(f"Loaded {len(pairs)} pairs", flush=True)

    if parallelize is None:
        parallelize = torch.cuda.device_count() > 1
    print(f"GPUs: {torch.cuda.device_count()}, parallelize: {parallelize}", flush=True)

    lm = HFLM(
        pretrained=model,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        dtype=dtype,
        softmax_dtype="float32",
        parallelize=parallelize,
    )

    sen2logprob = score_sentences(lm, pairs.sen_str.tolist() + pairs.swapped_sen_str.tolist())
    pairs["sen_logprob"] = pairs.sen_str.map(sen2logprob)
    pairs["swapped_sen_logprob"] = pairs.swapped_sen_str.map(sen2logprob)

    accuracy = (pairs.sen_logprob > pairs.swapped_sen_logprob).mean()
    print(f"Overall accuracy: {accuracy:.3f}", flush=True)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, model.replace("/", "__") + ".parquet")
    scores = pairs.drop(columns=["sen_str", "swapped_sen_str"])
    scores.to_parquet(output_path, index=False)
    print(f"Saved scores to {output_path}", flush=True)

    return scores


# The columns of a Gemini results file (eval_lm.google_api) that the prompted evaluation uses
PROMPT_COLUMNS = ["lang", "deprel", "doc_id", "language", "original_is_a", "gold", "prompt", "name_language"]


def eval_lm_prompted(
    model: str,
    prompt_files: list[str],
    output_dir: str,
    langs: list[str] | None = None,
    batch_size: int | str = "auto:8",
    max_batch_size: int = 1024,
    dtype: str = "auto",
    parallelize: bool | None = None,
) -> list[pd.DataFrame]:
    """Evaluate an instruction-tuned model the way Gemini was (eval_lm.google_api): with the exact prompts
    of Gemini results files (two sentences as A and B, asking which one is grammatical), each as a single
    user turn in the model's chat template, with thinking off (the template's default). Instead of sampling
    an answer, the log-probabilities of "A" and "B" as the first answer token are scored, in one forward
    pass per prompt; the answer is the more likely letter.

    Each prompt file is one mode (with or without the language name, its name_language column), and gives
    {output_dir}/{model with / replaced by __}_{withlang or nolang}.parquet, with per pair: lang, deprel,
    doc_id, language, original_is_a, gold, name_language, logprob_a, logprob_b, answer, correct, model.
    The prompt itself is not stored (it is in the prompt file). langs: only these languages (for tests).
    """
    if parallelize is None:
        parallelize = torch.cuda.device_count() > 1
    print(f"GPUs: {torch.cuda.device_count()}, parallelize: {parallelize}", flush=True)

    lm = HFLM(
        pretrained=model,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        dtype=dtype,
        softmax_dtype="float32",
        parallelize=parallelize,
    )
    tokenizer = lm.tokenizer
    answer_ids = {}
    for letter in "AB":
        ids = tokenizer.encode(letter, add_special_tokens=False)
        assert len(ids) == 1, f"{letter!r} is not a single token: {ids}"
        answer_ids[letter] = ids
    os.makedirs(output_dir, exist_ok=True)

    all_scores = []
    for prompt_file in prompt_files:
        prompts = pd.read_parquet(prompt_file, columns=PROMPT_COLUMNS)
        if langs:
            prompts = prompts[prompts.lang.isin(langs)].reset_index(drop=True)
        assert prompts.name_language.nunique() == 1, f"{prompt_file} mixes prompts with and without language name"
        mode = "withlang" if prompts.name_language.iloc[0] else "nolang"
        print(f"{prompt_file}: {len(prompts)} prompts ({mode})", flush=True)

        # The chat template already starts with BOS, so no special tokens are added. The context and answer
        # tokens are passed to lm-eval directly: its loglikelihood() would move trailing whitespace of the
        # context into the continuation. Both answers share the context, which lm-eval then runs only once.
        texts = [
            tokenizer.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
            for p in tqdm(prompts.prompt, desc="chat template")
        ]
        print("Example:", repr(texts[0]), flush=True)
        contexts = tokenizer(texts, add_special_tokens=False)["input_ids"]
        requests = [((text, letter), context, answer_ids[letter])
                    for text, context in zip(texts, contexts) for letter in "AB"]
        logprobs = [logprob for logprob, _ in lm._loglikelihood_tokens(requests)]

        scores = prompts.drop(columns=["prompt"])
        scores["logprob_a"] = logprobs[0::2]
        scores["logprob_b"] = logprobs[1::2]
        scores["answer"] = (scores.logprob_a > scores.logprob_b).map({True: "A", False: "B"})
        scores["correct"] = scores.answer == scores.gold
        scores["model"] = model
        p_ab = (torch.tensor(scores.logprob_a.to_numpy()).exp() + torch.tensor(scores.logprob_b.to_numpy()).exp())
        print(f"Accuracy ({mode}): {scores.correct.mean():.3f}; mean P(A) + P(B): {p_ab.mean():.3f}", flush=True)

        output_path = os.path.join(output_dir, f"{model.replace('/', '__')}_{mode}.parquet")
        scores.to_parquet(output_path, index=False)
        print(f"Saved scores to {output_path}", flush=True)
        all_scores.append(scores)

    return all_scores
