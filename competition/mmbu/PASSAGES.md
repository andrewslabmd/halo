# Optional caption checks

The complete [training and evaluation downloads](../docs/dataset-card.md) contain the caption answers. To verify them against the original publications, use the root conversation tables. These identify 320 training answers and 14 evaluation answers as `source_only`. They come from [MultiCaRe 3.0.1](https://zenodo.org/records/20416562) and [MedICaT](https://github.com/allenai/medicat).

From the repository root, follow [source reconstruction](RECOVERY.md). Set `DATA` to the root of one downloaded dataset repository and `ANSWERS` to a new local JSONL path outside the checkout. Caption recovery uses only the Python standard library and three release files, `coverage.json`, `index.jsonl.gz` and `conversations.jsonl.gz`.

```bash
python -m competition.mmbu.scripts.release.passages "$DATA" "$ANSWERS" --download
```

This command fetches the 54 MB MultiCaRe caption table. Training also reads the final 68 MB of the MedICaT archive to extract its caption table. The tool deletes temporary tables when finished.

## With local publisher files

If you already have the tables, or your server cannot supply the requested byte range, use the original files. Set `SRC` to the folder with [captions_and_labels.csv](https://zenodo.org/records/20416562/files/captions_and_labels.csv) and the extracted `release/` folder from the [MedICaT archive](https://ai2-s2-medicat.s3.us-west-2.amazonaws.com/2020-10-05/medicat_release.tar.gz). Evaluation needs only the CSV, so omit the `--medicat` line for that split.

```bash
python -m competition.mmbu.scripts.release.passages "$DATA" "$ANSWERS" \
  --multicare "$SRC/captions_and_labels.csv" \
  --medicat "$SRC/release/s2_full_figures_oa_nonroco_combined_medical_top4_public.jsonl"
```

## Use the answers

Pass `--passages "$ANSWERS"` to the [restore command](RECOVERY.md#assemble-one-split). Each line contains `id` and `answer` for one caption answer. Training answers keep their original formatting, including JSON strings for whole-figure questions.

The tool verifies the publisher tables and release files with SHA-256. It joins each image to its native filename. For MedICaT, either caption transcription can match. For MultiCaRe descriptions, the released stem precedes the finding from the caption. Each answer must reproduce the recorded hash of the complete training conversation or evaluation example. The tool checks every answer before creating a new output file and refuses to overwrite existing files.
