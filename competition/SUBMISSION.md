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

From the submitted checkout, [recover the missing examples](mmbu/RECOVERY.md) from publisher sources and [prepare each split](mmbu/TRAINING.md#inputs). Use a new `OUTPUT` directory outside the checkout for each command.

Run training on eight H100s.

```bash
MMBU_REFERENCE_ROOT="$TRAIN_SUPPLEMENT" torchrun --standalone --nproc_per_node=8 --module competition.mmbu.scripts.training.train --live-list "$TRAIN_DATA/train.json.gz" --config competition/mmbu/medministral-200k.yaml --cache "$CACHE" --output-dir "$OUTPUT" --staged-pictures "$TRAIN_DATA/pictures.sqlite"
```

For evaluation, set `MODEL` to the parent above or `andrewslabmd/MedMinistral-3B`. Set `SEED` to one evaluation seed. Each call generates and grades one model’s answers on one H100 and prints the score.

```bash
python -m competition.mmbu.evaluate --model "$MODEL" --seed "$SEED" --data "$EVAL_DATA" --output "$OUTPUT" --grade
```

To recompute both scores offline from the [recorded grades](evidence/), run `python competition/evidence/verify.py`.

## Sources and limits

We used the MMBU task format and Gemma 4 31B IT for text grading. The [study](docs/writeup.md) reports comparisons and limitations. We used the evaluation during development and some videos span splits. A complete rerun requires access to the [original sources](docs/dataset-card.md). The evaluation does not establish clinical performance.

## Acknowledgment

- Rules read and accepted by: @andrewslabmd, 2026-12-10
