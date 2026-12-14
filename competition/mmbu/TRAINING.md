# MedMinistral 3B | Reproducing the study

The White Circle Halo Competition entry uses the original adapter at step 6,250. It contains 24,707,072 BF16 LoRA parameters. The [model card](../docs/model-card.md), [source register](DATA-SOURCES.md), [paired analysis](../evidence/) and [case viewer](../medministral-site/index.html) describe the same experiment.

## Inputs

Run the commands from the repository root on the `work` branch, inside the [Halo Hopper 1.3.0 image](#training). Use Bash and a fresh working directory outside the checkout. Keep the same shell for the following steps. If training from scratch, skip to [training inputs](#training-inputs).

For evaluation, download [Eval-1500](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Eval). This ZIP contains all 1,500 questions and answers, 750 images, 209 marked views and the overlay data. It is the only dataset download needed for scoring.

```bash
set -e
WORK=$(mktemp -d "${TMPDIR:-/tmp}/medministral.XXXXXXXX")
echo "$WORK"
EVAL_URL=https://huggingface.co/datasets/andrewslabmd/MedMinistral-Eval/resolve/25aebfdf4be2a0ee8781555fe646ccaea411b206
curl -fLsS --retry 3 "$EVAL_URL/eval-1500-full.zip" -o "$WORK/eval-1500-full.zip"
(cd "$WORK" && echo "9b9327c9394072a118f9b5b027684831b6532ca94f2195d6c40869d01d655112  eval-1500-full.zip" | sha256sum -c -)
python -m zipfile -e "$WORK/eval-1500-full.zip" "$WORK"
EVAL_DATA="$WORK/eval-1500"
```

The evaluator reads `eval-1500.json.gz`, `eval-overlays.json.gz` and `images/` from this directory.

## Evaluation

The [manifest](../submission.yaml) scores one model and one seed per call. Use the prepared evaluation directory and one H100. The example below evaluates MedMinistral. For the parent, change `MODEL` to `mistralai/Ministral-3-3B-Instruct-2512-BF16`. Hub IDs also accept `org/repo@commit`. Use the same seed for both models. Any integer from 0 through 4294967295 works, including the reported seeds 1210, 1211 and 1212.

```bash
EVAL_DATA="$WORK/eval-1500"
MODEL=andrewslabmd/MedMinistral-3B
SEED=1210
OUTPUT="$WORK/scores/$MODEL/$SEED"
python -m competition.mmbu.evaluate --model "$MODEL" --seed "$SEED" --data "$EVAL_DATA" --output "$OUTPUT" --grade
```

The command generates answers, releases GPU memory, then grades the answers. It prints one JSON object with `score` out of 100 and writes `score.json`, `run.json`, `predictions.jsonl` and `judge-replies.jsonl` to the new directory. Use a fresh `OUTPUT` for every invocation. To validate the evaluation manifest without loading weights, replace `--grade` with `--dry-run`. Expect 1,500 questions, 750 pictures and 157 datasets.

### All three paired passes

To generate all six sets of answers and grade them together, use the paired mode.

```bash
EVAL_DATA="$WORK/eval-1500"
ADAPTER=andrewslabmd/MedMinistral-3B
python -m competition.mmbu.evaluate --model "$ADAPTER" --data "$EVAL_DATA" --paired --output "$WORK/paired"
python -m competition.evidence.grade --data "$EVAL_DATA" --paired "$WORK/paired" --infer "$WORK/judge-replies.jsonl"
```

To compare those answers with the public grade record, replace `--infer "$WORK/judge-replies.jsonl"` with `--saved`. To reuse your own judge outputs use `--replay "$WORK/judge-replies.jsonl"`. Run `python competition/evidence/verify.py` separately to check the [archived grades](../evidence/) offline without generating answers.

Each of 750 images has one task and one context question. Each of the 1,500 questions counts equally. A context question earns the fraction of its annotated fields answered correctly. We chose equal weighting after reviewing the results and applied it to all models. Gemma 4 31B IT compared the saved text answers and individual context fields with their references without seeing model names or images. For localization we measured the best intersection over union against the reference box. A value of 0.50 or higher passed.

Both models used greedy decoding, a 2,048-token limit and batch size 16. The three paired seeds 1210, 1211 and 1212 use the same checkpoint. We deduplicated identical grading prompts across runs. An H100 graded 25,130 comparisons and an H200 graded 234 with the same judge settings. The judge used greedy decoding, seed 1210 and up to 256 tokens per verdict. Fresh batches can differ from the cross-run schedule, so verify the archived grades separately.

The ordered prompts and decoded inputs hashed to `67cd59610f190bd99bf36ad93085f1f7925f56bb303220cd2c05ccf8a0369f13` for both the original and restored bundles.

### Comparing the six references

Use the [saved decisions](../evidence/) to inspect results offline. The following commands describe a new comparison. Set `BATCH` to 16 and `REF` to `qwen2`, `qwen4`, `gemma` or `medgemma`. Check that the provider permits downloads and that the current token has access to gated weights. The exact revisions are recorded in [compare.py](compare.py). Run each stage separately, checking the pilot before committing to a full run. Use a fresh directory per model.

```bash
python -m competition.mmbu.compare --model "$REF" --stage marked --data "$EVAL_DATA" --output "$WORK/refs/$REF"
python -m competition.mmbu.compare --model "$REF" --stage pilot --data "$EVAL_DATA" --output "$WORK/refs/$REF"
python -m competition.mmbu.compare --model "$REF" --stage full --data "$EVAL_DATA" --output "$WORK/refs/$REF" --batch-size "$BATCH"
python -m competition.evidence.grade --data "$EVAL_DATA" --predictions "$REF" "$WORK/refs/$REF/predictions.jsonl" --infer "$WORK/refs/$REF/verdicts.jsonl"
```

The first stage uses the task and context questions for one picture with a marked task view. The pilot has 40 questions across 20 pictures. The full pass reuses the answers already generated. Batches used 16 prompts, except for the remaining 1,460 MedGemma prompts after its pilot, where we used 64. MedGemma had no template switch to turn off reasoning. The original Gemma generation log describes the requested setting. The comparison records distinguish that setting from actual template support.

For the hosted models substitute `opus` or `astra` for `REF`. Supply the corresponding `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in the environment for generation only. Remove `--batch-size "$BATCH"` and include `--budget "$LIMIT"` in all three generation commands. Set LIMIT to your own spending limit in USD. The grading step needs no provider key. The seed on these records identifies the question set and grader. Neither API offered the same deterministic decoding controls as the local checkpoints.

## Training

We used Halo 1.3.0, the [exact logged recipe](medministral-200k.yaml) and the parent [Ministral 3 3B Instruct BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f). The training container digest was

```text
public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
```

We installed the [live source dependencies](live-training-requirements.txt) during the original setup. The install log added av 19.0.2, imagecodecs 2026.11.11, inflate64 1.0.4, nibabel 5.5.0, pydicom 3.0.2, pylibjpeg 2.1.0, pylibjpeg-libjpeg 2.5.0, pylibjpeg-openjpeg 2.6.0 and tifffile 2026.11.26. No data fetch or installation is part of the evaluation command.

We sampled 100,000 pictures from 274 datasets. Each picture had a description and one independent second conversation. We used 25,000 context prompts and 15,000 examples in each of five categories. These were whole image, outline identification, box identification, counting and localization. The [list builder](scripts/training/build_list.py) and [stager](scripts/training/stage_pictures.py) prepared the ordered list, rendered JPEGs, prompts and targets before training. Training read the verified SQLite copy on the node. It did not redraw marks at batch time.

One epoch used FSDP2 over eight H100s, BF16, one example per GPU, four accumulation steps and 32 examples per update. We used a maximum sequence length of 8,192, no packing, a cosine schedule with peak learning rate 0.0001, seed 20261209 and rank-16 LoRA with alpha 32 and dropout 0.05 on the language attention and MLP projections. The vision tower and projector stayed frozen. Training took 4 h 48 min 20 s from the first microbatch to exit.

### Inspecting the original source

This distribution includes the [source changes](../evidence/training/trainer.patch) needed to restore the five earlier modules, including the trainer, and the [original wrapper](../evidence/training/train_mix2.py.txt). Apply them only in a separate copy of this release for inspection. The training reader expects the original staging environment. Use the current portable reader for the release data.

```bash
git apply --unidiff-zero competition/evidence/training/trainer.patch
cp competition/evidence/training/train_mix2.py.txt train_mix2.py
shasum -a 256 competition/mmbu/scripts/training/train.py
```

The trainer digest is `b104c7509ffbcd16e8e63db2341c9cafcdcc142ab39d7a293f490440ae8b820b`.

## Training inputs

Use the [training release](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Train/tree/e32057712131dfa48284c14159a9c399cf056ada) on a disk with at least 32 GB free for data preparation, plus space for model weights and checkpoints. Set `TMPDIR` to a writable directory on that disk before running this block. The six ZIPs contain all the training views. The staging tool also reads the indexed rows in the root database and checks the held-out split.

```bash
set -e
WORK=$(mktemp -d "${TMPDIR:-/tmp}/medministral.XXXXXXXX")
echo "$WORK"
DATA="$WORK/train"
TRAIN_URL=https://huggingface.co/datasets/andrewslabmd/MedMinistral-Train/resolve/e32057712131dfa48284c14159a9c399cf056ada
mkdir -p "$DATA/all-images"
(
  cd "$DATA"
  curl -fLsS --retry 3 "$TRAIN_URL/SHA256SUMS" -o SHA256SUMS
  for file in coverage.json sources.csv index.jsonl.gz conversations.jsonl.gz \
      caption-credits.csv recovery.jsonl.gz splits.json holdout.zip pictures.sqlite \
      all-images/conversations-full.jsonl.gz all-images/part-{01,02,03,04,05,06}.zip; do
    curl -fLsS --retry 3 "$TRAIN_URL/$file" -o "$file"
    grep -F "  $file" SHA256SUMS | sha256sum -c -
  done
  for file in all-images/part-{01,02,03,04,05,06}.zip; do
    python -m zipfile -e "$file" all-images
  done
)
```

The staging tool reads the root conversation table and a separate file for 320 caption answers. This block copies those answers from the complete download and builds the training database.

```bash
python - "$DATA" "$WORK/answers.jsonl" <<'PY'
import gzip
import json
import sys
from pathlib import Path

data = Path(sys.argv[1])
with (
    gzip.open(data / "index.jsonl.gz") as index,
    gzip.open(data / "all-images/conversations-full.jsonl.gz") as full,
    open(sys.argv[2], "x", encoding="utf-8") as out,
):
    for row, example in zip(map(json.loads, index), map(json.loads, full), strict=True):
        if row["id"] != example["id"]:
            raise ValueError("Training order differs from index")
        if row["answer_status"] == "source_only":
            print(json.dumps({"id": row["id"], "answer": example["conversation"][1]}), file=out)
PY

TRAIN_SUPPLEMENT="$WORK/train-supplement"
TRAIN_DATA="$WORK/train-inputs"
python -m competition.mmbu.scripts.release.restore --data "$DATA" --originals "$DATA/all-images" \
  --passages "$WORK/answers.jsonl" --output "$TRAIN_SUPPLEMENT"
python -m competition.mmbu.scripts.release.prepare --data "$DATA" --supplement "$TRAIN_SUPPLEMENT" \
  --output "$TRAIN_DATA"
```

The final check should report `"rows_verified": 200000` and `"rows_missing": 0`. The `answers_included` count describes the root conversation table alone. Keep both output directories for training. The trainer reads `holdout.zip` from the supplement and `train.json.gz` and `pictures.sqlite` from the prepared inputs.

## Training command

Run on one node with eight H100s. Use the same `WORK` directory as in [training inputs](#training-inputs).

```bash
TRAIN_SUPPLEMENT="$WORK/train-supplement"
TRAIN_DATA="$WORK/train-inputs"
CACHE="$WORK/objects"
OUTPUT="$WORK/checkpoints"
MMBU_REFERENCE_ROOT="$TRAIN_SUPPLEMENT" torchrun --standalone --nproc_per_node=8 --module competition.mmbu.scripts.training.train --live-list "$TRAIN_DATA/train.json.gz" --config competition/mmbu/medministral-200k.yaml --cache "$CACHE" --output-dir "$OUTPUT" --staged-pictures "$TRAIN_DATA/pictures.sqlite"
```

This command calls the same Halo trainer directly and omits the timed save wrapper.

## Integrity records

| Original artifact | SHA-256 |
|---|---|
| Training list | `4d9c6e6c32c5f19c4eea35a5568098b4f9b272b07362dcfd9abb6f46ecf3f66e` |
| Staged pictures | `70667f5d5603e007debffad7574666e5fdab131b0c7246756f5bbd9eec7df6f7` |
| Adapter weights | `78b71390677143959b50b033ff58ce1c4286a6547771b91b09ce9a9730511cf6` |
| Evaluation manifest | `5f54972fa1366640fa3d7fbb975eeac2c30dcfe3592f7d9ae6abfcb0538b7840` |
| Evaluation overlays | `a7bef8d5c4ceebd1e95fd5acc17ab44d7b056dfc04e9b4cf137cd155b4be3b3e` |
