"""Evaluate Gemini models (Google Gen AI API) on word order minimal pairs, as a forced choice.

Each pair becomes one prompt with the two sentences as A and B, in random order, asking which one
is grammatical. Unlike word_order.py, this compares no log-probabilities: the model answers A or B.

Two ways to run it, with the same prompts and the same results dataframe:
- evaluate_pairs_sequential: one request at a time, results right away. For small tests.
- submit_batch_evaluation + collect_batch_evaluation: the Batch API, at half the price, but
  asynchronous (Google's target is within 24 hours, usually much faster). For large runs.

The API key is read by the SDK from the GEMINI_API_KEY environment variable.

From a notebook (with ../src on the path):
  from eval_lm.google_api import evaluate_pairs_sequential
  results = evaluate_pairs_sequential(pairs.sample(10, random_state=0), save_to="gemini_test.parquet")

  from eval_lm.google_api import submit_batch_evaluation, batch_evaluation_state, collect_batch_evaluation
  submit_batch_evaluation(pairs, "gemini_batches/flash_lite_nld")
  batch_evaluation_state("gemini_batches/flash_lite_nld")  # until JOB_STATE_SUCCEEDED
  results = collect_batch_evaluation("gemini_batches/flash_lite_nld", save_to="gemini_nld.parquet")
"""

import json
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

# Without the name of the language, so the model can't answer from what it knows about the
# language's word order in general
PROMPT_NO_LANGUAGE = PROMPT.replace(" in {language}", "")

PROMPT_COLUMNS = ["lang", "deprel", "doc_id", "language", "original_is_a", "gold", "prompt"]


def build_prompts(pairs: pd.DataFrame, seed: int = 0, name_language: bool = True) -> pd.DataFrame:
    """The prompt of each pair (columns lang, deprel, doc_id, sen_str, swapped_sen_str).

    Whether the original sentence is A or B is random, but fixed per pair (seeded by seed, lang,
    deprel and doc_id), so a pair gets the same order whatever subset of pairs it is in.
    Adds the columns language, original_is_a, gold and prompt. With name_language=False the
    prompt doesn't say which language the sentences are in (PROMPT_NO_LANGUAGE); the A/B order is
    the same either way.
    """
    template = PROMPT if name_language else PROMPT_NO_LANGUAGE
    names = language_names(sorted(pairs.lang.unique()))
    prompts = pairs.copy()
    prompts["language"] = prompts.lang.map(names)
    prompts["original_is_a"] = [random.Random(f"{seed}|{row.lang}|{row.deprel}|{row.doc_id}").random() < 0.5
                                for row in prompts.itertuples()]
    prompts["gold"] = prompts.original_is_a.map({True: "A", False: "B"})
    prompts["prompt"] = [
        template.format(language=row.language,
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


def generation_config(
    thinking_level: str = "minimal",
    include_thoughts: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 40,
    max_output_tokens: int = 1024,
) -> types.GenerateContentConfig:
    """The generation settings of every request; see evaluate_pairs_sequential."""
    return types.GenerateContentConfig(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level, include_thoughts=include_thoughts),
    )


def _response_fields(response: types.GenerateContentResponse, include_thoughts: bool) -> dict:
    """The answer, finish reason and token counts of one response."""
    candidate = response.candidates[0] if response.candidates else None
    parts = candidate.content.parts if candidate and candidate.content and candidate.content.parts else []
    usage = response.usage_metadata
    fields = {
        "raw_answer": "".join(p.text for p in parts if p.text and not p.thought) or None,
        "finish_reason": candidate.finish_reason.name if candidate and candidate.finish_reason else None,
        "prompt_tokens": usage.prompt_token_count if usage else None,
        "thought_tokens": (usage.thoughts_token_count or 0) if usage else None,
        "answer_tokens": usage.candidates_token_count if usage else None,
    }
    if include_thoughts:
        fields["thoughts"] = "".join(p.text for p in parts if p.text and p.thought) or None
    return fields


def _empty_fields(include_thoughts: bool) -> dict:
    fields = {"raw_answer": None, "finish_reason": None, "prompt_tokens": None, "thought_tokens": None,
              "answer_tokens": None, "error": None}
    if include_thoughts:
        fields["thoughts"] = None
    return fields


def _results(prompts: pd.DataFrame, rows: list[dict], model: str, thinking_level: str,
             name_language: bool, save_to: str | None) -> pd.DataFrame:
    """Combine prompts with the response fields (in the same order), score and optionally save."""
    results = prompts[PROMPT_COLUMNS].reset_index(drop=True)
    results = pd.concat([results, pd.DataFrame(rows)], axis=1)
    results["answer"] = results.raw_answer.map(parse_answer)
    results["correct"] = results.answer == results.gold
    results["model"] = model
    results["thinking_level"] = thinking_level
    results["name_language"] = name_language
    if save_to is not None:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        results.to_parquet(save_to)
    return results


def evaluate_pairs_sequential(
    pairs: pd.DataFrame,
    model: str = "gemini-3.1-flash-lite",
    thinking_level: str = "minimal",
    seed: int = 0,
    name_language: bool = True,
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
    itself, which the API doesn't return). name_language: whether the prompt names the language
    (see build_prompts).

    Returns per pair: lang, deprel, doc_id, language, original_is_a, gold, prompt, raw_answer, answer
    ("A", "B" or None if unparseable), correct, finish_reason, prompt_tokens, thought_tokens,
    answer_tokens, error (the message of a failed request), model, thinking_level, and thoughts if
    include_thoughts. Also written to the parquet file save_to, if given.
    """
    client = genai.Client()  # API key from GEMINI_API_KEY
    config = generation_config(thinking_level, include_thoughts, temperature, top_p, top_k, max_output_tokens)
    prompts = build_prompts(pairs, seed, name_language)

    rows = []
    for row in tqdm(prompts.itertuples(), total=len(prompts)):
        result = _empty_fields(include_thoughts)
        try:
            response = client.models.generate_content(model=model, contents=row.prompt, config=config)
        except errors.APIError as e:
            result["error"] = str(e)
        else:
            result.update(_response_fields(response, include_thoughts))
        rows.append(result)

    return _results(prompts, rows, model, thinking_level, name_language, save_to)


def submit_batch_evaluation(
    pairs: pd.DataFrame,
    job_dir: str,
    model: str = "gemini-3.1-flash-lite",
    thinking_level: str = "minimal",
    seed: int = 0,
    name_language: bool = True,
    include_thoughts: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 40,
    max_output_tokens: int = 1024,
) -> str:
    """Submit the same requests as evaluate_pairs_sequential as one Batch API job; returns its name.

    Writes to job_dir: prompts.parquet (the prompts, for collect_batch_evaluation), requests.jsonl
    (what is uploaded; one line per pair, keyed by its row in prompts.parquet) and job.json (the job
    name and settings). job_dir must not hold a job yet, so a job is never submitted twice by
    accident. The input file may be at most 2 GB; the number of tokens that can be queued in batch
    jobs at once depends on the account's tier, so split large runs over several jobs if needed.
    """
    job_dir = Path(job_dir)
    if (job_dir / "job.json").exists():
        raise FileExistsError(f"{job_dir} already holds a batch job ({job_dir / 'job.json'})")
    job_dir.mkdir(parents=True, exist_ok=True)

    config = generation_config(thinking_level, include_thoughts, temperature, top_p, top_k, max_output_tokens)
    # In the request JSON, the settings of GenerateContentConfig form the generationConfig
    config_json = config.model_dump(mode="json", exclude_none=True, by_alias=True)
    prompts = build_prompts(pairs, seed, name_language).reset_index(drop=True)
    prompts[PROMPT_COLUMNS].to_parquet(job_dir / "prompts.parquet")
    with open(job_dir / "requests.jsonl", "w") as f:
        for i, prompt in enumerate(prompts.prompt):
            request = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": config_json}
            f.write(json.dumps({"key": str(i), "request": request}, ensure_ascii=False) + "\n")

    client = genai.Client()  # API key from GEMINI_API_KEY
    uploaded = client.files.upload(file=job_dir / "requests.jsonl",
                                   config=types.UploadFileConfig(display_name=job_dir.name, mime_type="jsonl"))
    job = client.batches.create(model=model, src=uploaded.name, config={"display_name": job_dir.name})

    settings = {"job_name": job.name, "input_file": uploaded.name, "model": model, "thinking_level": thinking_level,
                "include_thoughts": include_thoughts, "seed": seed, "name_language": name_language, "n_requests": len(prompts),
                "config": config_json}
    (job_dir / "job.json").write_text(json.dumps(settings, indent=2))
    print(f"Submitted {len(prompts)} requests as {job.name} ({job.state.name})")
    return job.name


def batch_evaluation_state(job_dir: str) -> str:
    """The state of the batch job in job_dir, e.g. JOB_STATE_RUNNING or JOB_STATE_SUCCEEDED."""
    job_name = json.loads((Path(job_dir) / "job.json").read_text())["job_name"]
    # Keep the client in a variable: a temporary Client closes its connection when it is garbage
    # collected (Client.__del__), which can happen before .batches.get has sent the request
    client = genai.Client()  # API key from GEMINI_API_KEY
    job = client.batches.get(name=job_name)
    return job.state.name


def collect_batch_evaluation(job_dir: str, save_to: str | None = None) -> pd.DataFrame:
    """The results of the finished batch job in job_dir, as from evaluate_pairs_sequential.

    The raw output is kept in job_dir/responses.jsonl, so collecting again doesn't download it again.
    A request that failed has its message in the error column.
    """
    job_dir = Path(job_dir)
    settings = json.loads((job_dir / "job.json").read_text())
    responses_path = job_dir / "responses.jsonl"
    if not responses_path.exists():
        client = genai.Client()  # API key from GEMINI_API_KEY
        job = client.batches.get(name=settings["job_name"])
        if job.state.name not in {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}:
            raise RuntimeError(f"Batch job {job.name} is {job.state.name}" + (f": {job.error}" if job.error else ""))
        responses_path.write_bytes(client.files.download(file=job.dest.file_name))

    include_thoughts = settings["include_thoughts"]
    prompts = pd.read_parquet(job_dir / "prompts.parquet")
    rows = [_empty_fields(include_thoughts) for _ in range(len(prompts))]
    with open(responses_path) as f:
        for line in f:
            output = json.loads(line)
            row = rows[int(output["key"])]
            if "response" in output:
                # _from_response is how the SDK itself parses responses: it drops the fields the
                # SDK doesn't know yet (like usageMetadata.serviceTier), which model_validate rejects
                response = types.GenerateContentResponse._from_response(response=output["response"], kwargs={})
                row.update(_response_fields(response, include_thoughts))
            else:
                row["error"] = json.dumps(output.get("error", output), ensure_ascii=False)
    missing = sum(row["finish_reason"] is None and row["error"] is None for row in rows)
    if missing:
        print(f"{missing} of {len(rows)} requests have no output")

    return _results(prompts, rows, settings["model"], settings["thinking_level"],
                    settings.get("name_language", True), save_to)
