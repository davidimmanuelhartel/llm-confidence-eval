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

To check file structure and checksums, run `python3 scripts/validate.py`.

## Source and license

Source: [OpenAI SimpleQA](https://github.com/openai/simple-evals), [paper](https://arxiv.org/abs/2411.04368), [official CSV](https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv). This release uses a [pinned mirror](https://github.com/sentient-agi/OpenDeepSearch/blob/ec7aa06dc5ead71821a3d92ea56e54a8a9d16ece/evals/datasets/simple_qa_test_set.csv) of the 4,326-row source, identified by the Git blob hash in `manifest.json`. The upstream MIT license is included in `LICENSE`.
