# MedMinistral 3B evaluation

Run from the repository root with Python 3.10 or newer. The verifier uses the standard library and runs offline.

```bash
python competition/evidence/verify.py
```

The verifier checks file hashes, question and image pairings, task counts, consistency across identical judge inputs and localization thresholds. It calculates the scores from [individual grades](decisions.csv.gz) and checks every pass against [the results](summary.json). It does not load models or decide whether an answer deserves credit. For a fresh score on one H100, [prepare the evaluation inputs](../mmbu/TRAINING.md) and run the following command once per model and seed.

```bash
python -m competition.mmbu.evaluate --model "$MODEL" --seed "$SEED" --data "$EVAL_DATA" --output "$OUTPUT" --grade
```

The JSON result includes the overall `score` out of 100, `task` and `context` percentages, the model and the seed. The output directory retains the prediction file, judge replies and `score.json`. This path does not read the archived grades.

## Eval-1500

Each image contributes one task question and one context question. Task credit is binary. Context credit is the fraction of requested fields answered correctly, so a longer list of fields gives the question no extra weight. The overall score is 100 times the mean of all 1,500 question scores. We chose equal weighting after reviewing results and applied it to every model.

The main comparison averages three paired inference passes at seeds 1210, 1211 and 1212. Each model produced identical answers across those passes. They measure repeatability on fixed weights. Six comparison models and the additional checkpoint each have one pass. [Inference settings](inference.json) and the [manifest](manifest.json) give model revisions and prediction hashes. [Training measurements](training.csv) cover the released checkpoint.

## Grading

[Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) compared text answers with their references without the image or model name. The [task prompt](grade.py) accepts synonyms at the same specificity, requires complete sets and rejects conflicting counts. Context uses a [separate prompt per field](../mmbu/prompts/context-judge.txt). The judge receives the raw response if the required JSON cannot be parsed.

We used greedy decoding, seed 1210, thinking disabled and at most 256 tokens per verdict. Identical prompts share one decision. The parser accepts a complete, unambiguous terminal verdict, including a standalone final line of `RESULT 0` or `RESULT 1`. The manifest lists those plain terminal verdicts. Missing verdicts stop scoring.

For localization we compare predicted and annotated boxes in pixel coordinates. The highest intersection over union must reach 0.50. A missing box scores zero. Naming the content of a box supplied in the question is a separate text task.

In the compressed CSV, read `grade` as a string to preserve leading zeros. Each digit corresponds to a field in `fields` or to the single task decision. The `prompts` column records the corresponding SHA-256 digests. A box prediction has an `iou` value instead. Question and picture IDs are pseudonymous.

## Statistical comparisons

Run `python competition/evidence/intervals.py` with NumPy 2.3.5 to reproduce [statistics.json](statistics.json). We use the first paired pass and one pass per comparison model. For each task group we resample datasets with replacement 10,000 times, keeping all questions and models from a sampled source together. The intervals use the 2.5th and 97.5th percentiles. Groups with few sources can yield narrow intervals.

The file lists model order and comparator order. Paired triples give wins, losses and a two-sided exact binomial P value on discordant questions. These exploratory tests assume independent questions. Holm adjustment covers the ten task comparisons with Opus and Astra. The intervals exclude uncertainty in the labels and judge.

The [source map](sources.csv) identifies datasets also used in training and questions whose wording matched training before the shared output instructions. Within a source and task, a prompt group is single if it occurs once, constant if it repeats with one answer, and varied if it repeats with different answers. The sensitivity analysis excludes constant groups.
