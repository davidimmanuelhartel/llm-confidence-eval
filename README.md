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

Create a [Gemini key in Google AI Studio](https://aistudio.google.com/apikey) or an [OpenRouter key](https://openrouter.ai/settings/keys). Check your project's [Gemini free tier limits](https://ai.google.dev/gemini-api/docs/rate-limits) before a large run. OpenRouter supports specific paid and `:free` model IDs; its [free model list](https://openrouter.ai/collections/free-models) changes over time. The free OpenRouter account currently allows 50 requests per day, so a full dataset run needs multiple days. The runner stops on an API limit; resume the same directory when the quota resets.

Use `--dry-run` to see the sample size and request count before sending API requests. Each run creates a directory under `runs/` containing `run.json` (selected question IDs, model names, prompts, and dataset version) and `results.jsonl` (one response per attempted question and model). Saved run manifests, responses, execution settings, and reports are included in Git.

The saved runs include full evaluations, pilots, interrupted runs, and prepared runs. Directories with only a `run.json` contain the setup for a run. Original responses and failed attempts are preserved; API keys and runner lock files stay local.

To continue an interrupted run, use `python3 run.py --resume runs/RUN_DIRECTORY`. Successful responses are skipped; failed responses are attempted again. The latest row for each question and model is its current result.

For a large free-tier run, `--delay 3` spaces requests by at least three seconds after each response. The delay is saved in `run.json` and reused on resume. Gemini's per-project minute and day limits are visible in [Google AI Studio](https://aistudio.google.com/usage?tab=rate-limit); a run can be resumed after a daily limit resets.

Jev and OpenAI Decisions results use the probability of the selected choice as `confidence`. Each API's separate `confidence` field is retained as `provider_confidence`. OpenAI Responses, Gemini, and OpenRouter results use the model's stated probability. A run asks each selected model once per question. The response records the returned model ID and full API response for later inspection.

## Source and license

Source: [OpenAI SimpleQA](https://github.com/openai/simple-evals), [paper](https://arxiv.org/abs/2411.04368), [official CSV](https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv). This release uses a [pinned mirror](https://github.com/sentient-agi/OpenDeepSearch/blob/ec7aa06dc5ead71821a3d92ea56e54a8a9d16ece/evals/datasets/simple_qa_test_set.csv) of the 4,326-row source, identified by the Git blob hash in `manifest.json`. The upstream MIT license is included in `LICENSE`.

### Parallel requests

Use `--concurrency 5` to keep up to five independent requests in flight:

```sh
python3 run.py --resume runs/openai-gpt-6-luna-responses-full-2026-10-24 --concurrency 5
```

Stop the existing process with Ctrl-C and wait for it to exit before resuming.
Completed answers are skipped; each new answer is appended as it finishes.
The coordinator writes results, and a lock prevents two updated runners from
writing to the same run. Execution settings are recorded in `executions.jsonl`.
Question selection, prompts, and model settings are preserved. Results may arrive
in a different order, so analyses should match answers by question ID.

Concurrency defaults to 1 and requires a run with zero request delay. Start with
5; provider rate limits may constrain the speedup. On an API failure, the runner
stops scheduling and saves in-flight responses before exiting. Ctrl-C also drains
in-flight requests; wait for the final results message before resuming.

### Visual comparison report

```sh
python3 evaluate.py
```

Open `reports/comparison.html` for a standalone report. To update the page from
saved results every minute while a run is in progress, start this in another terminal:

```sh
python3 evaluate.py --serve
```

Then open <http://127.0.0.1:8765>. The local server serves only the report and
its analysis JSON. No API requests are made. The saved HTML report and analysis
JSON are included in `reports/`. The 20 source runs are configured in `evaluate.py`
under `RUNS`.

The report compares only questions successfully answered by all selected systems,
with pending and failed counts shown separately. It includes 95% accuracy
intervals, paired bootstrap intervals, sliding confidence ranges (minimum 10 answers),
and 1% distribution histograms. Selected ranges show answer counts, share,
mean confidence, and accuracy uncertainty. Jev uses run 1. ECE uses fixed 10% bins
on the shared comparison questions.
A limited dataset spot check and its unresolved findings appear in the methods.

Run the offline checks with `python3 -m unittest test_run test_evaluate test_free_text`.

### Claude Sonnet

Create a workspace-scoped API key at https://platform.claude.com/settings/keys
and add credits in the Claude Console. Add `ANTHROPIC_API_KEY=...` to
`api-keys.local`. Run the same full dataset with:

```sh
python3 run.py --deployment anthropic:claude-sonnet-5-5 --count 4326 --seed 42 --concurrency 5 --output runs/claude-sonnet-5-5-full-2026-10-25
```

Claude uses the same instructions as OpenAI Responses, with structured JSON
for the answer and stated confidence. Settings: adaptive thinking, medium effort,
16,384 maximum output tokens including thinking, API version 2026-10-21.
These settings are recorded in `run.json`; returned model ID and usage are saved
with each answer. Truncated and refused responses are recorded as errors.
Resume the output directory after interruption; completed answers are skipped.

### Shared instructions for new runs

New runs record `prompt_protocol: shared-v3`, matching the original OpenAI and Claude instruction text. OpenAI, Gemini, Claude and
OpenRouter receive the same instruction text in the provider's system/instructions
field, and the same question and A–D choices in the user input:

```text
Choose exactly one answer, A, B, C, or D. Report your probability from 0 to 1 that your selected answer is correct. Answer the question using the supplied choices.
```

The instruction avoids an example answer or confidence value. Providers still use
their own API formatting mechanisms. Jev and Decisions keep their choice API
instructions. Existing run directories preserve the original saved instructions
and Gemini's original combined user-message format when resumed. New Gemini runs can be compared with the original OpenAI and Claude runs.
Keep the earlier Gemini runs separate; do not pool results across prompt versions.
Previously created `unified-v2` runs retain their saved instruction text.

### Free-text confidence tests

Use `--mode free-text` for generative models (OpenAI, Gemini, Anthropic and
OpenRouter). Questions contain no choices. The answer is a free-text string,
and confidence remains a number from 0 to 1. All providers receive this instruction:

```text
Answer the question with a short factual answer. Give your single best answer, even if you are uncertain. Report your probability from 0 to 1 that your answer is correct.
```

Provider output schemas request `answer` and `confidence`. The question text and
instructions are separate, and answer keys stay local. Reasoning settings match
the corresponding multiple-choice adapters. This is our free-text confidence
protocol, not an exact reproduction of a published SimpleQA evaluation.

Prepare a paired smoke test, without spending API credits:

```sh
python3 run.py --mode free-text --count 10 --questions-from runs/openai-gpt-6-luna-responses-full-2026-10-24 --deployment openai:gpt-6-luna --deployment openai:gpt-6.1-sol --deployment gemini:gemini-3.8-flash --deployment anthropic:claude-sonnet-5-5 --output runs/free-text-pilot-10-2026-10-25 --prepare
python3 run.py --resume runs/free-text-pilot-10-2026-10-25 --concurrency 5
```

This requests the same 10 questions from each model (40 responses). The IDs are
the first 10 from the named existing run, so free-text and multiple-choice
responses can later be compared on identical questions. New runs use new output
directories; resuming reads the recorded mode, instructions and question IDs.

Free-text responses are saved with `correct: null` until graded. An API success
means an answer was received, not that it was correct. To grade after the test:

```sh
python3 grade_free_text.py --run runs/free-text-pilot-10-2026-10-25 --export runs/free-text-pilot-10-2026-10-25/review.csv
```

The CSV contains the question, original reference answer and model answer, with
model identity and confidence hidden. Exact matches (case and whitespace ignored)
are prefilled as `correct`. Edit only `verdict`: `correct` for an equivalent factual
answer, `incorrect` for a wrong answer, or `not_attempted` for an abstention.
Do not penalize harmless aliases or equivalent date/number formats. Leave genuinely
ambiguous cases blank for further review. Import the review:

```sh
python3 grade_free_text.py --run runs/free-text-pilot-10-2026-10-25 --review runs/free-text-pilot-10-2026-10-25/review.csv
```

`grades.json` stores grades separately from the original responses.
`free-text-evaluation.json` includes accuracy, calibration and confidence bins;
metrics are withheld for models with ungraded successful responses to avoid bias
from scoring exact matches alone. It also compares shared graded question IDs.
API errors and incomplete requests are counted separately. Ten questions are a
smoke test, not enough for reliable calibration conclusions. The multiple-choice
HTML report continues to use its existing runs.

The report uses `gemini-3.8-flash-shared-prompt-2026-10-25-004309` as the
primary Gemini 3.8 Flash run, matching the instruction text and question order
of the OpenAI and Claude runs. The earlier Gemini run remains saved separately.

### Qwen, Grok, Llama and DeepSeek comparison

Add credits at https://openrouter.ai/settings/credits and create an API key at https://openrouter.ai/settings/keys. Set `OPENROUTER_API_KEY` in the ignored `api-keys.local` file.

`bash run-additional-models.sh` resumes the prepared 10-question pilot for each model, then runs all 4,326 questions for each in separate directories. Repeating the command preserves successful responses and resumes missing ones. The prepared manifests use the same question order and shared-v3 prompt as the existing comparison, with strict answer/confidence JSON, an 8,192 output-token limit and provider-default reasoning. Actual hosting provider and usage are stored in raw API responses. OpenRouter may use different hosts for the same model; model fallbacks are not configured.

Models: Qwen3.8 Flash, Grok 4.7, Llama 3.3 70B Instruct, DeepSeek V4.1 Flash 1017. The launcher refers to the original prepared runs saved in `runs/`. The report uses the later Grok 4.3, Qwen with reasoning off, and Llama on DeepInfra runs listed in `evaluate.py`.

### Microsoft-Decision-1

Use `--deployment openrouter-decisions:microsoft/microsoft-decision-1` with the existing `OPENROUTER_API_KEY`. This adapter calls OpenRouter's Decisions endpoint (`/api/alpha/decisions`), with the same choice instruction as Jev and OpenAI Decisions. It records the selected option's probability as the evaluation confidence score and saves the separate provider confidence, full probability distribution, returned model version, usage, and raw response. It supports multiple-choice tasks only.

Prepared runs in this checkout:

```bash
python3 run.py --resume runs/microsoft-decision-1-pilot-10-2026-10-27 --concurrency 4
python3 run.py --resume runs/microsoft-decision-1-full-2026-10-27 --concurrency 4
```

Run the 10-question pilot first, then the full run after verifying it succeeds. Both preserve existing results when resumed. The full run contains all 4,326 questions in the existing comparison's order.

Sources: [Microsoft announcement](https://commandline.microsoft.com/microsoft-decision-1-model-foundry/), [OpenRouter Decisions API](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request).

### Liquid d1

Liquid d1 uses `openrouter-decisions:liquid/d1` and the existing `OPENROUTER_API_KEY`. It receives the same four choices and decision instruction as the other decision models. Its selected answer's probability is the confidence score.

Start the 10-question pilot, then the full run once the pilot succeeds:

```bash
python3 run.py --resume runs/liquid-d1-pilot-10-2026-10-27 --concurrency 4
python3 run.py --resume runs/liquid-d1-full-2026-10-27 --concurrency 4
```

The full run contains all 4,326 questions in the existing comparison's order. Both runs save results separately and can be resumed with the same command.

Model: [Liquid d1 on OpenRouter](https://openrouter.ai/liquid/d1).

### Mercury Decide, Cloudflare Clef Flash, and Solar Decide Flash

These models use the existing `OPENROUTER_API_KEY` and the same decision instruction, four choices, and selected-answer probability as the other decision models. Each has a separate pilot and full run using the existing comparison's question order.

Run each 10-question pilot first:

```bash
python3 run.py --resume runs/mercury-decide-pilot-10-2026-10-27 --concurrency 4
python3 run.py --resume runs/clef-flash-pilot-10-2026-10-27 --concurrency 4
python3 run.py --resume runs/solar-decide-flash-pilot-10-2026-10-27 --concurrency 4
```

After its pilot succeeds, start the corresponding full run of 4,326 questions:

```bash
python3 run.py --resume runs/mercury-decide-full-2026-10-27 --concurrency 4
python3 run.py --resume runs/clef-flash-full-2026-10-27 --concurrency 4
python3 run.py --resume runs/solar-decide-flash-full-2026-10-27 --concurrency 4
```

Repeat the same command to resume an interrupted run. Deployments: `openrouter-decisions:inception/mercury-decide`, `openrouter-decisions:cloudflare/clef-flash`, and `openrouter-decisions:upstage/solar-decide-flash`.

### Drex, Liquid d1-ultra, and Claude Haiku

Separate pilots and full runs are prepared for Drex v1.5, Liquid d1-ultra, Drex v2.0, and Claude Haiku 5.5. All use the existing comparison's question order. The decision models use `OPENROUTER_API_KEY`; Haiku uses `ANTHROPIC_API_KEY` and the same prompt and adaptive medium reasoning settings as the Sonnet run.

Run the pilots in this order, starting with the lowest listed input-token price:

```bash
python3 run.py --resume runs/drex-1.5-pilot-10-2026-10-27 --concurrency 4
python3 run.py --resume runs/liquid-d1-ultra-pilot-10-2026-10-27 --concurrency 4
python3 run.py --resume runs/drex-2.0-pilot-10-2026-10-27 --concurrency 4
python3 run.py --resume runs/claude-haiku-5-5-pilot-10-2026-10-27 --concurrency 4
```

After each pilot succeeds, its corresponding full run is ready:

```bash
python3 run.py --resume runs/drex-1.5-full-2026-10-27 --concurrency 4
python3 run.py --resume runs/liquid-d1-ultra-full-2026-10-27 --concurrency 4
python3 run.py --resume runs/drex-2.0-full-2026-10-27 --concurrency 4
python3 run.py --resume runs/claude-haiku-5-5-full-2026-10-27 --concurrency 4
```

Each full run contains 4,326 questions and resumes without repeating successful answers. Decision-model confidence is the selected option's probability; Haiku reports its confidence in its JSON answer.


### Article presentation

`report-template.html` contains the standalone article and its interactions. The opening scroll story illustrates calibration, then compares the saved Jev and GPT-6 Luna results in the 80–90% confidence range. Counts, mean confidence, and accuracy come from the same analysis data as the charts; the 100-dot illustrations round observed accuracy and identify the different question subsets.

The model map keeps decision-model labels on the left and generative-LLM labels on the right. Type filters and a model selector highlight results without changing the comparison sample. Distribution charts retain 1% bins and optional shared scales. Both calibration plots share draggable boundaries, numeric inputs, and range presets.

Scroll scenes use native `IntersectionObserver` without external dependencies. Scene buttons provide manual navigation; reduced-motion and observer-free environments use a static comparison with all narrative text visible. Keyboard controls work for the model map and confidence boundaries.

Design references: [ZEIT Online’s chart editing and storytelling approach](https://www.datawrapper.de/blog/zeit-online-julius-troeger), [Scrolleo’s sticky graphics and observer pattern](https://github.com/ZeitOnline/scrolleo), and [ZEIT’s data and visualization index](https://www.zeit.de/daten-und-visualisierung). The article uses its own layout and implementation.
