# MedMinistral 3B

Team lead: @andrewslabmd

Track: `ft-mistral` · Best-use tracks: `modal`, `lovable` · Public branch: `work`

Parent: `mistralai/Ministral-3-3B-Instruct-2512-BF16`

We converted existing biomedical image annotations into descriptions and questions. We used Halo to fine-tune the language layers with LoRA while keeping the vision encoder and projector fixed. On Eval-1500, the number of correct task answers rose from 112 to 356 out of 750.

## Results

Each task and context question carries equal weight. Context credit is the fraction of annotated fields answered correctly. We selected this weighting after inspecting results. Each paired pass used one H100, greedy decoding, batch size 16 and a 2,048-token limit. The training seed was 20261209.

| Evaluation seed | Ministral | MedMinistral |
|---|---:|---:|
| 1210 | 21.79 | 66.94 |
| 1211 | 21.79 | 66.94 |
| 1212 | 21.79 | 66.94 |
| Mean out of 100 | 21.79 | 66.94 |

## Reproduction

To check both scores offline, run `python competition/evidence/verify.py` from the repository root.

For fresh evaluation on one H100, [download and extract Eval-1500](mmbu/TRAINING.md#inputs). Set `EVAL_DATA` to the extracted `eval-1500` directory. Use the parent above or `andrewslabmd/MedMinistral-3B` for `MODEL`, one evaluation seed for `SEED` and a new `OUTPUT` directory for each call.

```bash
python -m competition.mmbu.evaluate --model "$MODEL" --seed "$SEED" --data "$EVAL_DATA" --output "$OUTPUT" --grade
```

For training on eight H100s, [prepare the full training set](mmbu/TRAINING.md#training-inputs) and use the [training paths](mmbu/TRAINING.md#training-command).

```bash
MMBU_REFERENCE_ROOT="$TRAIN_SUPPLEMENT" torchrun --standalone --nproc_per_node=8 --module competition.mmbu.scripts.training.train --live-list "$TRAIN_DATA/train.json.gz" --config competition/mmbu/medministral-200k.yaml --cache "$CACHE" --output-dir "$OUTPUT" --staged-pictures "$TRAIN_DATA/pictures.sqlite"
```

## Sources and limits

We used the MMBU task format and Gemma 4 31B IT for text grading. The [study](docs/writeup.md) reports comparisons and limitations. We used the evaluation during development and some videos span splits. Both [datasets](docs/dataset-card.md) include the images and answers used in the study. The evaluation does not establish clinical performance.

## Acknowledgment

- Rules read and accepted by: @andrewslabmd, 2026-12-10
