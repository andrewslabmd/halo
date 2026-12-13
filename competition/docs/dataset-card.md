---
license: other
license_name: source-specific
license_link: https://github.com/andrewslabmd/halo/tree/work/competition/mmbu/DATA-SOURCES.md
language: en
tags:
  - medical-imaging
  - visual-question-answering
  - halo
---

# MedMinistral | Training and evaluation data

MedHue Labs LLC · White Circle Halo Competition · Mistral post-training track

[Read the study](https://medministral.lovable.app) · [Reproduce the results](https://github.com/andrewslabmd/halo/blob/work/competition/mmbu/TRAINING.md)

Each row pairs the original prompt with a source link and an image identifier. The text is available separately from the images. Where an answer reproduces a third-party passage without a clear grant for redistribution, the row links to the source and leaves that answer blank.

| Split | Sources | Prompts | Answers | Images used | Images included | Complete examples included |
|---|---:|---:|---:|---:|---:|---:|
| Training | 274 | 200,000 | 199,680 | 100,000 | 45,424 | 90,848 |
| Eval-1500 | 157 | 1,500 | 1,486 | 750 | 258 | 516 |

The training set has 320 source-only answers (93 MedICaT, 227 MultiCaRe). Eval-1500 has 14 (14 MultiCaRe). These are article captions or passages drawn from them. The downloadable files retain the original order, including rows whose images must be obtained from the publisher.

The split indexes overlap by 152 source datasets. We tested publisher retrieval for nine additional EndoVis 2018 frames, including five marked inputs. The retrieval command reconstructs and hash-checks all 18 additional records, including their answers. This brings the independently checked total to 534 examples on 267 images. The remaining 483 evaluation images and 54,576 missing training images have source pointers without a verified end-to-end public restore. The reported scores include all 750 evaluation images.

## Files

- Start with `conversations.jsonl.gz`. Each JSON line has the original `messages`, user text in `question`, the `answer`, a `publisher` URL and the source path or native identifier. Join to the index by `id`. Position numbers start at zero. Image entries in messages are placeholders or relative paths.
- Training answers are the original strings, including the original JSON formatting. For evaluation, apply `json.loads` to `answer` when `answer_is_json` is true to recover a list, object or number. A null answer with `answer_status=source_only` means the passage remains at its source. When available, `answer_prefix` preserves the project's introductory words separately.
- `text_provenance` distinguishes project wording and factual labels (`project`), credited article excerpts (`credited_caption`) and external passages (`source_caption`). See `article_url` for PMC records and `caption-credits.csv` for article authors, figures, licenses and edits to reproduced passages.
- `index.jsonl.gz` provides one entry per conversation. It includes the item, record identifiers, source version, source path or native identifier where available, view, checksums and separate image and answer availability. Use the recorded order.
- `sources.csv` maps every source in this split to its publisher, citation, recorded access route, terms, license link where known and row counts. `hpa-attribution.csv` gives individual credits for Human Protein Atlas version 26. Keep those notices with redistributed examples.
- `splits.json` records the holdout version, grouping and selection counts. `coverage.json` gives split-specific totals and SHA-256 checksums. The original database hash refers to the private source database. The export has a different schema and checksum.
- The training repository uses a new SQLite database with clean JPEGs in `pictures`, the original sealed position, JSON conversation and optional marked JPEG in `examples`, and a `metadata` table. Use the position column when joining to the full index. Missing source records leave gaps.
- The evaluation repository includes `examples.jsonl.gz`, the available context images in `images/` and `overlays.json.gz` with the fitted pixels and drawing geometry for 85 marked tasks. The original test has 209 marked tasks.

[Training index](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Train) · [Evaluation index](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Eval)

Run `python sources.py .` in either dataset folder to audit source links and counts. Use `--source DATASET` or `--row ID` to inspect individual views.

## Preparation and recovery

Use the [recovery guide](https://github.com/andrewslabmd/halo/blob/work/competition/mmbu/RECOVERY.md) to list the required publisher files and prepare each split. The [passage script](https://github.com/andrewslabmd/halo/blob/work/competition/mmbu/PASSAGES.md) recovers 320 training answers and 14 evaluation answers from the original MedICaT and MultiCaRe records. It checks each complete conversation or example against the recorded hash.

The recovery plan pairs native views and object identifiers with the drawing styles and checksums in `recovery.jsonl.gz`. Source images and annotations outside this download must be obtained under the relevant publisher terms. The training split also provides `holdout.zip` for checking the training list against fingerprints of the excluded items.

From the submitted Halo checkout, set `DATA` to the local dataset directory and choose a new output file.

```bash
python -m competition.mmbu.scripts.release.prepare --data "$DATA" --verify-available
python -m competition.mmbu.scripts.release.restore --data "$DATA" --plan --output sources.jsonl
```

The [run guide](https://github.com/andrewslabmd/halo/blob/work/competition/mmbu/TRAINING.md) includes the full commands. Final preparation verifies the complete split before scoring or training.

## Construction and leakage checks

Every training picture has one description and one further conversation. The second pass contains 25,000 context questions and 15,000 each for whole-image classification, outline identification, box identification, counting and localization. Evaluation uses one task and one context question per image. The 750 tasks comprise 425 whole-image, 126 outline, 83 box, 63 count and 53 localization questions.

Descriptions come from source captions or scripted descriptions of annotations. Questions use scripted templates and source annotations. Codex and Claude Code assisted preparation and review. Model provenance is incomplete by row. The authors of source captions and published questions retain their credits.

Training excludes the frozen picture pool and MMBU development images. The source and pixel checks found no confirmed copies across training and evaluation. Publisher partitions can contain different frames of a single video. For example, 3D-STARES video 1 contributes frame 11797 to training and frame 13742 to evaluation. Of 750 task prompts, 439 repeated training wording on different pictures.

## Terms and changes

Each source retains its recorded terms. Credits, license links and publisher information are in `sources.csv`. Included images were selected from sources recorded as CC0, CC BY 3.0 or CC BY 4.0, subject to the component review. The source material may have been decoded, cropped, tiled, resized, converted to RGB, JPEG encoded, or marked using the source annotations. Text can be reformatted or generated from labels. The image and annotation terms apply independently of text availability. Keep the article credits and original notices with any excerpts. No single license is asserted over all source material.
