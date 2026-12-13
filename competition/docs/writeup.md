# MedMinistral 3B

Team lead: @andrewslabmd

Mario A Flores · MedHue Labs LLC · White Circle Halo Competition

## Can a fine-tuned 3B model outperform frontier models on biomedical image tasks?

We used Halo to fine-tune Ministral 3B on 100,000 biomedical images. Across 750 image questions, correct answers rose from 112 to 356.

We gave each model 83 biomedical images with a box around the region in question. MedMinistral 3B answered 55 correctly, Claude Opus 5.5 answered 37 and GPT-6 Astra answered 26. The original Ministral 3B got 11 right.

## What’s inside the box?

![Surgical frame with the instrument tip marked](../medministral-site/images/cholect50-cfcafa5f.png)

Which instrument tip is marked by the box in this laparoscopic cholecystectomy frame?

| Model | Answer |
|---|---|
| MedMinistral 3B | **grasper ✓** |
| GPT-6 Astra | clip applier |
| Claude Opus 5.5 | hook |
| Ministral 3B | Babcock clamp |

[Nwoye et al., CAMMA, CholecT50](https://github.com/CAMMA-public/cholect50), VID75, frame 695. Resized and marked for evaluation. The marked image is available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## What changed

We trained the language layers of Ministral 3 3B using Halo. We wanted to measure how far a small model could get with a common format for biomedical images and their annotations. We left the image encoder and the projector fixed.

Each of the 100,000 images contributed two examples. The first was a description. The second was a question about a finding, a marked region, a count, a location or the image context. We used all 200,000 conversations in one epoch. Rank-16 LoRA and a global batch of 32 gave 6,250 updates on eight H100s.

On Eval-1500, Ministral answered 112 of 750 task questions correctly. After training it answered 356. The overall score rose from 21.79 to 66.94 out of 100. Each of 750 images has one task and one context question. Each of the 1,500 questions counts equally. A context question earns the fraction of its annotated fields answered correctly. We chose equal weighting after reviewing the results and applied it to all models.

| Paired seed | Ministral | MedMinistral |
|---|---:|---:|
| 1210 | 21.7867 | 66.9367 |
| 1211 | 21.7867 | 66.9367 |
| 1212 | 21.7867 | 66.9367 |

Those passes repeat inference with one trained checkpoint. In the first pair, MedMinistral corrected 268 errors and introduced 24 new ones. Gemma 4 31B IT compared text answers and individual context fields with their references without seeing model names or images. For localization we measured the best intersection over union against the reference box. A value of 0.50 or higher passed. A judge can still reject a reasonable answer or accept an incorrect one. It cannot resolve errors in the image annotations.

## Which tasks improved?

MedMinistral improved on all five task groups and on image context. On whole images, correct answers went from 53 to 180 out of 425. For outlined regions, they rose from 13 to 61 out of 126. Context accuracy rose from 28.64% to 86.41%. The table gives three-run means for Ministral and MedMinistral and a single pass for each other model. Opus and Astra ran with low reasoning effort and no tools.

| Model | Task accuracy | Context | Score out of 100 |
|---|---:|---:|---:|
| MedMinistral 3B | 47.47% | 86.41% | 66.94 |
| GPT-6 Astra | 39.33% | 36.40% | 37.87 |
| Claude Opus 5.5 | 42.13% | 32.61% | 37.37 |
| Qwen3.5-4B | 26.53% | 37.52% | 32.03 |
| Qwen3.5-2B | 23.47% | 33.44% | 28.46 |
| MedGemma 1.5 4B IT | 19.20% | 30.73% | 24.96 |
| Gemma 3 4B IT | 15.87% | 30.48% | 23.17 |
| Ministral 3 3B Instruct | 14.93% | 28.64% | 21.79 |

We resampled the 157 source datasets 10,000 times, keeping answers paired within each image. On task accuracy, the 95% intervals for MedMinistral’s advantage in percentage points were +27.08 to +38.55 against Ministral, -2.55 to +13.65 against Opus and +1.50 to +14.79 against Astra. These intervals use the first paired run.

## Limitations

When the models had to draw the box themselves, MedMinistral located 13 of 53 targets, Opus 20 and Astra 23. These were different images from the 83 above.

We found 130 cases where a source repeated a question with the same answer. Excluding those groups changes the task mix. On the remaining 620 questions, MedMinistral got 243 right, Opus 250 and Astra 231. One endoscopy source supplied 46 of the 63 counting questions, all with a reference count of one. Dense fields pose a different problem. On a fluorescence image with 126 annotated nuclei, MedMinistral predicted 153.

## Checkpoint selection

We evaluated the checkpoint from step 6,250. A further 20,000 examples on different images gave 65.59 on Eval-1500. We changed both the amount and composition of training data, so this comparison cannot separate their effects.

We used the evaluation during development. Of 750 task prompts, 439 reused wording from training. Different frames of the same video can occur across splits. We also found questions that left out a grading scale or referred to an absent mark. Those questions remain in the reported scores. This study does not establish clinical performance.

## Reproduction and credits

The [recovery guide](../mmbu/RECOVERY.md) lists the source files needed for each question. For material distributed by its publisher, the scripts recover the caption text, render local images and annotations and check the hashes of the resulting inputs. Some sources require separate access.

The [run guide](../mmbu/TRAINING.md) covers the parent, recipe and evaluation commands. The [dataset card](dataset-card.md) lists the available material and the original sources needed for a complete rerun. See the [279-source register](../mmbu/DATA-SOURCES.md) and [recorded decisions](../evidence/). The eight featured examples in the [interactive study](https://huggingface.co/spaces/andrewslabmd/MedMinistral) show saved answers from seed 1210. The separate browser demo runs quantized weights locally.

## Platforms used

We prepared the data on AWS and trained MedMinistral on eight Modal H100s for 4 hours and 48 minutes. We used Modal for evaluation and the Anthropic and OpenAI APIs for the Claude and GPT comparisons. Hugging Face hosts the model, datasets and demo. We built the interactive study with Lovable.

The task format comes from MMBU. Claude Code and Codex assisted software and data preparation. The [model card](model-card.md) and manifest record versions and sources.
