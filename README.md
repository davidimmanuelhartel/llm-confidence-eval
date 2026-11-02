# LLM Confidence Eval

Confidence scores from **19 models** answering the same **4,326 factual questions**.
Decision models return the probability of their chosen answer; generative LLMs
state their confidence alongside the answer.

- `data/`: fixed questions and answer key.
- `models.json`: model IDs, exact prompts, and provider settings.
- `results/`: one JSONL file per model, with one result per question.
- `run.py`: summarize the saved results or reproduce the experiment.

## Read the results

Python 3.10 or later; no dependencies to install.

```sh
python3 run.py
```

This prints accuracy, average confidence, their gap, and the Brier score.
The comparison uses the **4,309 questions answered successfully by every model**.
Failed responses remain in the files with `status: "error"`. Each successful row
includes the answer, confidence, correctness, timestamp, and original API response.

## Reproduce

Put the keys you need in `api-keys.local` as `KEY=value`, or set environment variables.
The local key file is ignored by Git.

| Provider | Key |
| --- | --- |
| Jev | `TYPESAFE_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |

```sh
python3 run.py --model all
python3 run.py --model jev --count 100
python3 run.py --list
```

New responses go to `reproduced/`, one file per model. Repeat the same command to
resume: successful answers are skipped and failed answers are retried. Use
`--output PATH` for a separate reproduction, `--concurrency 4` to set parallel
requests, or `--dry-run` to preview without API calls. Summarize a reproduction
with `python3 run.py --output reproduced`.

The question order, prompts, and model settings match the saved experiment.
Live reproduction requires API credits; model updates and sampling can change answers.

## Dataset

[SimpleQA](https://github.com/openai/simple-evals) asks short factual questions.
We kept its original answers and added three distractors, mainly from other
answers of the same type. This makes a multiple-choice task; its scores differ
from the original free-text benchmark. Distractors may be weak or ambiguous.
Source details and checksums are in `manifest.json`; the license is MIT.

Offline tests: `python3 -m unittest discover -s tests`.
