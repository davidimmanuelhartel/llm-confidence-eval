# How reliable are language model confidence scores?

When a model says it is 85% sure, how often does it get the answer right? I compared the probability a decision model assigns to its chosen option with the confidence a generative LLM reports when asked directly.

[Interactive article and charts](https://www.davidhartel.com/blog/language-model-confidence) · [Dataset construction](data/README.md) · [Saved predictions](results/) · [Prompts and settings](models.json)

## Main findings

The generative LLMs answered more questions correctly. The decision models gave better calibrated scores on average. These are equal-weight averages over models, evaluated on the same **4,309 questions**.

| Confidence source | Models | Accuracy ↑ | Mean absolute gap ↓ | Calibration error ↓ | Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected option probability | 10 | 61.2% | 5.1 pp | 5.5 pp | 0.178 |
| Self-reported probability | 9 | 74.7% | 11.7 pp | 13.1 pp | 0.185 |

The gap measures how far a model’s mean confidence falls from its accuracy. Overestimates and underestimates can cancel out. Expected calibration error (ECE) measures the absolute gap inside each of ten equal-width bins and weights it by answer count. Both columns use percentage points. The Brier score averages the squared error between the chosen answer’s probability and its binary outcome.

## Reproduce the comparison offline

From the repository root, use Python 3.10+ on Linux or macOS. The runner uses POSIX file locking. All commands below use the standard library and require no API keys.

```sh
python3 -m experiments.report
python3 run.py
python3 -m unittest discover -s tests
```

The first command reproduces the table in probability units. Multiply accuracy, absolute gap and ECE by 100. The second prints each model’s metrics, including its **signed** confidence gap. The tests check the published group results, bin boundaries, provider parsing, interrupted runs and resume behaviour.

## What I built

I adapted OpenAI’s [SimpleQA](https://openai.com/index/introducing-simpleqa/) to give both model families the same four choices. I built the provider adapters, saved the responses, graded each choice against the original key and compared the two ways of obtaining confidence. The interactive charts use these saved runs.

| Step | Implementation |
| --- | --- |
| Verify the frozen questions and answer key | [src/datasets.py](src/datasets.py) |
| Send requests and extract probabilities | [src/inference.py](src/inference.py) |
| Validate settings and grades, select shared answers | [src/evaluation.py](src/evaluation.py) |
| Calculate accuracy, gap, ECE and Brier score | [src/calibration.py](src/calibration.py) |
| Aggregate the two groups | [experiments/report.py](experiments/report.py) |

## Experimental setup and limitations

I added three alternatives to each of 4,326 questions, mostly from answers of the same type. The models saw the question and shuffled options. For generative models I requested one letter and a probability in the same response. I scored the probabilities as returned. Seventeen questions had a failed response from at least one model, so I excluded them from every model’s comparison.

Recognising an answer differs from recalling it. A [manual check of 24 questions](data/README.md) found weak alternatives and ambiguous wording. Model sizes, training and reasoning budgets differ, and I used one confidence prompt. The comparison cannot isolate the effect of architecture. Before using these scores to route work to a reviewer, I’d test the proposed cutoff on held-out examples from that application.

## Computational cost

Offline scoring makes **zero API calls**. A full live run schedules 19 × 4,326 = **82,194** model–question pairs before retries. OpenRouter usage records include a cost for 56,236 rows, totalling approximately **$7.74**. The other providers’ charges are missing from that subtotal. The full bill is unknown. The report sums the recorded costs directly.

## Run new inference

Preview the request count first. This command makes no network requests.

```sh
python3 run.py --model all --dry-run
```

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
# Full paid run: python3 run.py --model all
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

The [MIT license](LICENSE) includes the OpenAI attribution.
