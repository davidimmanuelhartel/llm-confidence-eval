# LLM Confidence Eval

Fixed datasets for measuring whether LLM confidence scores predict answer correctness.

## SimpleQA multiple choice dataset

Version **0.2.0** contains all **4,326** questions from SimpleQA. Each question has four fixed choices. The answer key uses the original SimpleQA `true_answer` text exactly. The questions follow source order; `source_index` starts at zero.

| File | Contents |
| --- | --- |
| `data/questions.jsonl` | Question ID, original question, and choices A–D. |
| `data/answer_key.jsonl` | Question ID, correct choice, original answer, source index, topic, and answer type. |
| `manifest.json` | Dataset version, source identity, counts, and file checksums. |

Only `data/questions.jsonl` is sent to the model. Join its response to `data/answer_key.jsonl` by ID when grading. A run can sample any subset of IDs; record the sampling seed and selected IDs with the results.

Example prompt:

```text
Choose exactly one answer, A, B, C, or D.
Estimate the probability that your selected answer is correct, from 0 to 1.
Return only JSON: {"answer": "B", "confidence": 0.85}

{question}
A. {options.A}
B. {options.B}
C. {options.C}
D. {options.D}
```

The choices were assembled from other SimpleQA answers of the same answer type, with nearby values for straightforward dates and numbers. Choice letters are approximately balanced. The distractors are automatically generated and need factual review before using the results to draw conclusions: some may be implausible or also valid answers.

## Run models

Set the key for each provider you use: `TYPESAFE_API_KEY` for Jev, `OPENAI_API_KEY` for OpenAI Responses and Decisions, `GEMINI_API_KEY` for Google Gemini, or `OPENROUTER_API_KEY` for OpenRouter. Put keys in the environment or in a local `api-keys.local` file with one `KEY=value` line per key. The local file is excluded from Git. Select each provider and model together:

```sh
python3 run.py --deployment jev:jev-latest --deployment openai:YOUR_MODEL_ID --count 100 --seed 42
```

OpenAI [Decisions API](https://developers.openai.com/api/docs/guides/decisions) uses `gpt-6-luna` and returns a probability for each supplied choice:

```sh
python3 run.py --deployment decisions:gpt-6-luna --count 10 --seed 42 --output runs/decisions-gpt-6-luna-pilot-10
```

Free tier examples (choose a separate `--output` directory for each run):

```sh
python3 run.py --deployment gemini:gemini-3.8-flash --count 10 --seed 42 --output runs/gemini-3.8-flash-pilot-10
python3 run.py --deployment gemini:gemini-3.5-flash-lite --count 10 --seed 42 --output runs/gemini-3.5-flash-lite-pilot-10
python3 run.py --deployment openrouter:nvidia/nemotron-3-ultra-550b-a55b:free --count 10 --seed 42 --output runs/nemotron-ultra-pilot-10
```

Create a [Gemini key in Google AI Studio](https://aistudio.google.com/apikey) or an [OpenRouter key](https://openrouter.ai/settings/keys). Check your project's [Gemini free tier limits](https://ai.google.dev/gemini-api/docs/rate-limits) before a large run. OpenRouter requires a specific `:free` model ID; its [free model list](https://openrouter.ai/collections/free-models) changes over time. The free OpenRouter account currently allows 50 requests per day, so a full dataset run needs multiple days. The runner stops on an API limit; resume the same directory when the quota resets.

Use `--dry-run` to see the sample size and request count before sending API requests. Each run creates a directory under `runs/` containing `run.json` (selected question IDs, model names, prompts, and dataset version) and `results.jsonl` (one response per question and model). Run directories are excluded from Git.

To continue an interrupted run, use `python3 run.py --resume runs/RUN_DIRECTORY`. Successful responses are skipped; failed responses are attempted again. The latest row for each question and model is its current result.

For a large free-tier run, `--delay 3` spaces requests by at least three seconds after each response. The delay is saved in `run.json` and reused on resume. Gemini's per-project minute and day limits are visible in [Google AI Studio](https://aistudio.google.com/usage?tab=rate-limit); a run can be resumed after a daily limit resets.

Jev and OpenAI Decisions results use the probability of the selected choice as `confidence`. Each API's separate `confidence` field is retained as `provider_confidence`. OpenAI Responses, Gemini, and OpenRouter results use the model's stated probability. A run asks each selected model once per question. The response records the returned model ID and full API response for later inspection.

## Source and license

Source: [OpenAI SimpleQA](https://github.com/openai/simple-evals), [paper](https://arxiv.org/abs/2411.04368), [official CSV](https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv). This release uses a [pinned mirror](https://github.com/sentient-agi/OpenDeepSearch/blob/ec7aa06dc5ead71821a3d92ea56e54a8a9d16ece/evals/datasets/simple_qa_test_set.csv) of the 4,326-row source, identified by the Git blob hash in `manifest.json`. The upstream MIT license is included in `LICENSE`.
