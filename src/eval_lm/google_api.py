"""Evaluate Gemini models (Google Gen AI API) on word order minimal pairs, as a forced choice.

Each pair becomes one prompt with the two sentences as A and B, in random order, asking which one
is grammatical. Unlike word_order.py, this compares no log-probabilities: the model answers A or B.

The API key is read by the SDK from the GEMINI_API_KEY environment variable.

From a notebook (with ../src on the path):
  from eval_lm.google_api import evaluate_pairs
  results = evaluate_pairs(pairs.sample(10, random_state=0), save_to="gemini_test.parquet")
"""

import random
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import errors, types
from tqdm import tqdm

from experiments.languages import language_names

PROMPT = """Here are two sentences in {language}. One of them is grammatical, the other is not.

A: {sen_a}
B: {sen_b}

Which sentence is grammatical? Answer with only the letter A or B."""


def build_prompts(pairs: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """The prompt of each pair (columns lang, deprel, doc_id, sen_str, swapped_sen_str).

    Whether the original sentence is A or B is random, but fixed per pair (seeded by seed, lang,
    deprel and doc_id), so a pair gets the same order whatever subset of pairs it is in.
    Adds the columns language, original_is_a, gold and prompt.
    """
    names = language_names(sorted(pairs.lang.unique()))
    prompts = pairs.copy()
    prompts["language"] = prompts.lang.map(names)
    prompts["original_is_a"] = [random.Random(f"{seed}|{row.lang}|{row.deprel}|{row.doc_id}").random() < 0.5
                                for row in prompts.itertuples()]
    prompts["gold"] = prompts.original_is_a.map({True: "A", False: "B"})
    prompts["prompt"] = [
        PROMPT.format(language=row.language,
                      sen_a=row.sen_str if row.original_is_a else row.swapped_sen_str,
                      sen_b=row.swapped_sen_str if row.original_is_a else row.sen_str)
        for row in prompts.itertuples()
    ]
    return prompts


def parse_answer(text: str | None) -> str | None:
    """"A" or "B", or None if the answer is anything else."""
    if text is None:
        return None
    answer = text.strip().strip(".:*()'\"").upper()
    return answer if answer in {"A", "B"} else None


def evaluate_pairs(
    pairs: pd.DataFrame,
    model: str = "gemini-3.1-flash-lite",
    thinking_level: str = "minimal",
    seed: int = 0,
    save_to: str | None = None,
    include_thoughts: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 40,
    max_output_tokens: int = 1024,
) -> pd.DataFrame:
    """Ask model which sentence of each pair is grammatical, one request at a time.

    pairs needs the columns lang, deprel, doc_id, sen_str and swapped_sen_str (as from
    word_order.load_pairs). thinking_level: "minimal" (Gemini 3.x Flash and Flash-Lite), "low",
    "medium" or "high"; Gemini 4 models don't accept "minimal". max_output_tokens includes the
    thinking tokens. With include_thoughts, a summary of the thinking is kept (not the thinking
    itself, which the API doesn't return).

    Returns per pair: lang, deprel, doc_id, language, original_is_a, gold, prompt, raw_answer, answer
    ("A", "B" or None if unparseable), correct, finish_reason, prompt_tokens, thought_tokens,
    answer_tokens, error (the message of a failed request), model, thinking_level, and thoughts if
    include_thoughts. Also written to the parquet file save_to, if given.
    """
    client = genai.Client()  # API key from GEMINI_API_KEY
    config = types.GenerateContentConfig(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level, include_thoughts=include_thoughts),
    )
    prompts = build_prompts(pairs, seed)

    rows = []
    for row in tqdm(prompts.itertuples(), total=len(prompts)):
        result = {"raw_answer": None, "finish_reason": None, "prompt_tokens": None, "thought_tokens": None,
                  "answer_tokens": None, "error": None}
        try:
            response = client.models.generate_content(model=model, contents=row.prompt, config=config)
        except errors.APIError as e:
            result["error"] = str(e)
        else:
            candidate = response.candidates[0] if response.candidates else None
            parts = candidate.content.parts if candidate and candidate.content and candidate.content.parts else []
            usage = response.usage_metadata
            result.update(
                raw_answer="".join(p.text for p in parts if p.text and not p.thought) or None,
                finish_reason=candidate.finish_reason.name if candidate and candidate.finish_reason else None,
                prompt_tokens=usage.prompt_token_count,
                thought_tokens=usage.thoughts_token_count or 0,
                answer_tokens=usage.candidates_token_count,
            )
            if include_thoughts:
                result["thoughts"] = "".join(p.text for p in parts if p.text and p.thought) or None
        rows.append(result)

    results = prompts[["lang", "deprel", "doc_id", "language", "original_is_a", "gold", "prompt"]].reset_index(drop=True)
    results = pd.concat([results, pd.DataFrame(rows)], axis=1)
    results["answer"] = results.raw_answer.map(parse_answer)
    results["correct"] = results.answer == results.gold
    results["model"] = model
    results["thinking_level"] = thinking_level

    if save_to is not None:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        results.to_parquet(save_to)
    return results
