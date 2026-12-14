# Optional reconstruction from publisher files

For evaluation or training, use the [complete evaluation ZIP](TRAINING.md#inputs) or the [complete training download](TRAINING.md#training-inputs). Both include the model inputs and answers.

The steps below are for checking how a view or caption was derived from the publisher's files. They use the root tables in the [training](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Train) or [evaluation](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Eval) repository. The plan identifies inputs outside those tables, including inputs already in the full archives. Run from the submitted checkout. For this route, use the [source decoding dependencies](live-training-requirements.txt) and the access terms in the [source register](DATA-SOURCES.md).

## Identify the source files

Set `DATA` to one downloaded split and `WORK` to a new directory outside the checkout. Use separate working directories for training and evaluation.

```bash
mkdir -p "$WORK"
python -m competition.mmbu.scripts.release.restore --data "$DATA" --plan --output "$WORK/sources.jsonl"
python "$DATA/sources.py" "$DATA" --source endovis2018
```

The plan lists each input to reconstruct, with a publisher link, native identifier, file or member, view selectors, original dimensions and hashes. Two questions can share an image. Reuse the same source view. The publisher files and annotations stay local.

## Supply the images

Set `ORIGINALS` to a directory you control. The following paths are relative to that directory. Replace names in angle brackets with values in the plan.

- For ordinary files, extract the source file under `<dataset>/<source_path_or_id>`. The reader supports raster images, video frames, DICOM, NIfTI, TIFF tiles and NumPy rows where the matching selector is present.
- For a derived view, use the native member, frame, slice, reconstruction, channel or tile specified in the plan. Export the decoded RGB view as a lossless PNG at `views/<rgb_sha256>.png`, with no scaling or task annotation. This step is source-specific. The reader checks the RGB hash and dimensions before applying the split's resizing and JPEG settings.
- For a marked question, select the publisher annotation identified by `object_id`. Save its binary mask at the plan's `annotation` path, with nonzero foreground and zero background. Use the original grid or the projected grid. For a rectangle, use the same path with a `.json` extension and store the source box as `[x, y, width, height]`. The reader projects the box or mask, checks the projected pixels and applies the stored drawing style. Do not draw on the source picture.
- If resuming from rendered files, a clean fitted PNG can go under `fitted/<rgb_sha256>.png`. Previously rendered JPEGs go under `images/<image_sha256>.jpg`. A marked evaluation task always needs the clean view and annotation so the evaluator can redraw it. Each resulting JPEG must match the indexed hash.

## Assemble one split

```bash
python -m competition.mmbu.scripts.release.passages "$DATA" "$WORK/answers.jsonl" --download
python -m competition.mmbu.scripts.release.restore --data "$DATA" --originals "$ORIGINALS" --passages "$WORK/answers.jsonl" --output "$WORK/supplement"
python -m competition.mmbu.scripts.release.prepare --data "$DATA" --supplement "$WORK/supplement" --output "$WORK/inputs"
```

For evaluation, append `--download-endovis` to the second command to retrieve nine selected frames and their annotations directly. The [passage guide](PASSAGES.md) explains how to recover the 320 training and 14 evaluation answers from the original caption records offline.

The training supplement contains a staged database and a hash index of the frozen holdout. The final training directory uses the same read-only database through a hard link when supported. Keep the supplement for the training split check. Set `TRAIN_SUPPLEMENT` to the supplement and `TRAIN_DATA` to the inputs directory. For evaluation set `EVAL_DATA` to the evaluation inputs directory. Keep these paths when using the [training and scoring commands](TRAINING.md).

The final check requires all 200,000 training examples or all 1,500 evaluation examples. Publisher availability and authorization are separate from the hash checks. A correct hash confirms the exact model input. It does not grant redistribution rights.
