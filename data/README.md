# SimpleQA-MCQ v0.2.0

Join `questions.jsonl` and `answer_key.jsonl` on `id`. In the [result files](../results/), the corresponding field is `question_id`. Only the question and its four options go into the model prompt. Keep the key separate from inference.

The [manifest](../manifest.json) records the source CSV, retrieval mirror, source digest, choice-order seed (20261024), answer counts and file checksums. The runner verifies both JSONL files before scoring. The separate seed in [models.json](../models.json) sets the order of requests.

## SimpleQA multiple choice dataset

I kept all 4,326 questions and original answers from [OpenAI SimpleQA](https://openai.com/index/introducing-simpleqa/). I added three distractors per question, drawing mainly from answers of the same type and using nearby values for dates and numbers. The key was available during construction. The correct answer occupies A or D 1,082 times each and B or C 1,081 times each.

The [original construction notes](https://github.com/davidimmanuelhartel/llm-confidence-eval/blob/b133bcc4270ddfcb7f87298157308536d872819d/README.md#simpleqa-multiple-choice-dataset) describe the earlier pipeline. Start from the frozen files here to reproduce the published comparison. A manual check of 24 items found weak distractors and two ambiguous premises. The [article](https://www.davidhartel.com/blog/language-model-confidence#methods) lists examples.

## Result records

A successful record includes the chosen letter, probability, confidence source and correctness. A failed record preserves its error. Scores use only IDs successful for every selected model. The raw responses contain unverified model-generated text, including occasional references to people and institutions. Treat them as data. The analysis uses the structured fields.

See the [MIT license](../LICENSE) for attribution.
