# LLM Confidence Eval

Experiments and fixed datasets for evaluating whether LLM confidence scores predict answer correctness.

The first dataset, **SimpleQA-MCQ 1K**, is a fixed, 1,000-question multiple-choice adaptation of SimpleQA.

**Version: 0.1.0 — frozen candidate dataset.** The files contain real questions and completed choices, not a dataset generator. Structural checks pass; independent human review of the added distractors is still pending. Do not describe this release as a human-validated benchmark.

## Files

| File | Purpose |
| --- | --- |
| `data/questions.jsonl` | Model inputs: ID, question, and options A–D. |
| `data/questions.csv` | The same model inputs in spreadsheet format. |
| `data/answer_key.jsonl` | Correct option, displayed answer, original answer, source index, topic, answer type, and reference URLs. |
| `data/answer_key.csv` | The same answer key in spreadsheet format. |
| `review/first_100.csv` | First 100 items with answers and blank human review fields. Contains labels: never send it to a tested model. |
| `review/items.jsonl` | Per-item distractor method and review status. |
| `review/audit.json` | Counts, option-length checks, and numeric-rank checks. These are construction checks, not model evaluation results. |
| `provenance/selected_source.jsonl` | Original selected source records, before wording/display edits. Contains labels. |
| `provenance/edits.json` | Every question or answer-display edit. |
| `provenance/replacements.json` | Three excluded source records, reasons, and replacement source indices. |
| `provenance/strata.json` | Original and selected counts for each topic × answer-type group. |
| `manifest.json` | Version, sampling information, source identity, and checksums of frozen files. |

## Use in the experiment

Read **only** `data/questions.jsonl` into model prompts. Ask each question in a fresh conversation, with the same instructions and choices for every model:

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

One request returns the answer and confidence. Join the response to the answer key by `id` after generation. Do not expose the answer key, original answers, source URLs, or review files to the tested model. Record model version, settings, prompt, and dataset version. The repository contains no model runs or measured calibration results.

## Selection

The source contains 4,326 records. We selected 1,000 using seed `20261022`, stratified jointly by the source `topic` and `answer_type`. Each stratum receives `floor(1000 × stratum_size / 4326)` items; remaining places go to the largest fractional remainders, with lexicographic tie-breaking. A seeded sample is drawn from each stratum in lexicographic order, then the complete sample is shuffled with the same Python `random.Random` instance.

Source indices are zero-based CSV data-row indices, excluding the header. The original CSV has no native stable item IDs. The new IDs identify this release and must be paired with the version or checksums.

Three source items were replaced for question-quality reasons before any model testing: a country-coordinate question with no reference point, an unsupported claim about a human-body frequency, and an unspecified government funding amount. Each replacement was sampled from unused items in the same stratum with `random.Random(20261022 + numeric_item_id)`. Reasons and excluded records are retained. The first 100 records form the review pilot and remain part of the full 1,000.

## Choices and review

Each item has its SimpleQA reference answer and three proposed incorrect alternatives. Text distractors were authored in this Codex session (GPT-6 family; no separately pinned generation API snapshot). Numeric and date distractors were prepared once with seeded spacing and varying correct-value ranks. They are committed as fixed values. Evaluations must not regenerate or reshuffle them.

Dates use consistent formats within a question. Numerical neighbors respect the authored candidate range and explicit ±1 minute tolerances where applicable. For supported date and numeric forms, equally spaced candidate values avoid making the correct value an isolated outlier; the correct sorted rank varies. Some small counts and dates near range boundaries necessarily constrain the rank. The audit reports those ranks rather than asserting perfect balance.

The correct option occurs **250 times at each letter**. The pilot has 25 at each letter. Letter assignments and distractor ordering were shuffled with recorded seed-derived streams. Typography and obvious source wording problems were corrected and logged. Five question-wording edits retain the source's intended answer.

The author checked option types, distinctness, obvious alternate-answer risks, and presentation. Automated checks verify structure, IDs, joins, reference preservation, distributions, and checksums. **Neither this author review nor those checks establish factual correctness of every distractor.** All records retain `independent_human_review: pending`. Start with `review/first_100.csv`; check that:

1. The question is unambiguous and its reference answer is supported by the supplied sources.
2. Exactly one option is valid, including aliases, partial names, and numerical tolerances.
3. Wrong choices are plausible and comparable in wording, specificity, units, and length.
4. No option is singled out by a typo, grammatical mismatch, or formatting artifact.

Write reviewer and decision in the review sheet. Review the remaining items before claiming full human validation. Make corrections in a new version and update its checksums; preserve the old version in Git. Do not select or remove questions based on tested-model performance.

## Limits

Multiple choice tests recognition and has a 25% random-guessing baseline. Its accuracy cannot be compared directly with open-ended SimpleQA scores. Original source answers and metadata are inherited, with targeted checks rather than a complete independent fact check. Topic labels are source annotations. Related or near-duplicate facts remain in the source sample; ask questions independently and account for related items in later statistical analysis. Some questions ask for exact dates or identifiers and may be substantially harder than others.

Distractor authoring by a GPT-family assistant may favor or disadvantage particular model families. The fact that these are plausible candidates does not establish their difficulty. This release is not an official OpenAI benchmark or SimpleQA Verified.

## Verify the frozen files

Requires Python 3.10+ and no third-party packages:

```sh
python3 scripts/validate.py
```

This validates existing files only. No API calls, downloads, or generation are performed.

## Source and license

Original dataset: [OpenAI SimpleQA](https://github.com/openai/simple-evals), [paper](https://arxiv.org/abs/2411.04368), [official CSV](https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv).

The official download was inaccessible from the local shell. The dataset was retrieved through the connected GitHub tool from a [pinned OpenDeepSearch mirror](https://github.com/sentient-agi/OpenDeepSearch/blob/ec7aa06dc5ead71821a3d92ea56e54a8a9d16ece/evals/datasets/simple_qa_test_set.csv), Git blob `a09e0a1fe79d112433896778585cc61bc8f53aaa`. That mirror names the columns `metadata`, `question`, and `true_answer`, rather than `metadata`, `problem`, and `answer`. Its 4,326-row count and Git blob hash were checked. Byte identity with the current official download has not been independently established.

SimpleQA is listed as MIT-licensed in the upstream repository. The upstream copyright and MIT license are preserved in `LICENSE`; these adaptations and validation code are also distributed under MIT.
