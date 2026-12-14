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

Both datasets include all images, prompts and answers used in the study. Each marked view is a second rendering of an image already in the split.

| Dataset | Sources | Images | Marked views | Examples with answers |
|---|---:|---:|---:|---:|
| [MedMinistral-Train](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Train) | 274 | 100,000 | 30,000 | 200,000 |
| [Eval-1500](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Eval) | 157 | 750 | 209 | 1,500 |

## Evaluation

Download [eval-1500-full.zip](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Eval/resolve/25aebfdf4be2a0ee8781555fe646ccaea411b206/eval-1500-full.zip) and extract it. The [evaluator](../mmbu/TRAINING.md#evaluation) reads the `eval-1500` directory. It contains the questions, answers and paths in `eval-1500.json.gz`, the JPEGs in `images/` and the drawing data in `eval-overlays.json.gz`.

## Training

The [all-images directory](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Train/tree/e32057712131dfa48284c14159a9c399cf056ada/all-images) contains the six ZIPs, the complete conversations and the image lookup table. To inspect individual examples, extract all six ZIPs into one directory. Match `id` in `conversations-full.jsonl.gz` to `id` in `views.csv`. The `image` column gives the relative JPEG path. Each `conversation` contains the messages and the answer, in that order.

To train with Halo, follow [Training inputs](../mmbu/TRAINING.md#training-inputs). The commands download the archives and supporting files, verify the examples in training order and prepare the database the trainer reads.

## Source records

Both repositories include `index.jsonl.gz` for the source identifiers, views and hashes. Match the `dataset` field to `sources.csv` for publisher links, versions, citations and recorded terms. The two splits share 152 source datasets. The [source register](../mmbu/DATA-SOURCES.md) lists all 279.

The availability fields in the root index and `coverage.json` describe the root tables only. Use the complete downloads above for the full sets. The [source reconstruction guide](../mmbu/RECOVERY.md) is optional for readers who want to rebuild views from publisher files.

## Construction and leakage checks

Every training picture has one description and one independent question. The questions include 25,000 context questions and 15,000 each for whole-image classification, outline identification, box identification, counting and localization. Evaluation uses one task and one context question per image. The 750 tasks comprise 425 whole-image, 126 outline, 83 box, 63 count and 53 localization questions.

Descriptions come from source captions or scripted descriptions of annotations. Questions use scripted templates and source annotations. Codex and Claude Code assisted preparation and review. Model provenance is incomplete by row. The authors of source captions and published questions retain their credits.

Training excludes the frozen picture pool and MMBU development images. The source and pixel checks found no confirmed copies across training and evaluation. Publisher partitions can contain different frames of a single video. For example, 3D-STARES video 1 contributes frame 11797 to training and frame 13742 to evaluation. Of 750 task prompts, 439 repeated training wording on different pictures.

## Terms and changes

Each source retains its recorded terms. Credits, license links and publisher information are in `sources.csv`. See `caption-credits.csv` for article and figure credits and `hpa-attribution.csv` for Human Protein Atlas credits. The source material may have been decoded, cropped, tiled, resized, converted to RGB, JPEG encoded, or marked using the source annotations. Text can be reformatted or generated from labels. The image and annotation terms apply independently of text availability. Keep the article credits and original notices with any excerpts. No single license is asserted over all source material.
