---
base_model: mistralai/Ministral-3-3B-Instruct-2512-BF16
pipeline_tag: image-text-to-text
library_name: peft
license: apache-2.0
language: en
tags:
  - halo
  - lora
  - medical-imaging
  - biomedical
---

# MedMinistral 3B

MedHue Labs LLC · White Circle Halo Competition · Mistral post-training track

[Read the study](https://medministral.lovable.app) · [Reproduce the results](https://github.com/andrewslabmd/halo/blob/work/competition/mmbu/TRAINING.md)

MedMinistral 3B answers questions about biomedical images. It can identify a cell in a blood smear, name an instrument in a surgical frame or locate a finding on a chest X-ray.

We fine-tuned Ministral 3B with Halo on 100,000 images. On Eval-1500, correct answers rose from 112 to 356 out of 750 image questions. On questions about a boxed region, the model went from 11 to 55 correct out of 83.

This download contains a **LoRA adapter** for [Ministral 3 3B Instruct BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f). The example script downloads the base weights separately. Use it for research. The model has no clinical validation.

## Try it

The examples below show saved outputs. For live inference, use the [local quick start](#quick-start). [Run the model in your browser](https://huggingface.co/spaces/andrewslabmd/MedMinistral). The optional demo uses a quantized ONNX model, WebGPU and about 3.7 GB of downloads. Your image stays on your device. Its output can differ from the BF16 results below.

## Example answers

These three examples were selected from Eval-1500 because the answers match the source annotations. They show the questions and final outputs from one run (seed 1210). The [evaluation records](https://huggingface.co/andrewslabmd/MedMinistral-3B/blob/main/results.json) include the full prompts and references.

### Dermoscopy · ISIC 2018

![Dermoscopy · ISIC 2018](../medministral-site/images/isic2018-18c98388.jpg)

Which dermoscopic features are present in this skin image?

`{"answer": ["globules", "pigment network"]}`

[Image source](https://challenge.isic-archive.com/data/) · ISIC 2018 challenge (Codella et al. 2019; Tschandl et al. 2018) as cited on the owner data page

### Lymph node histology · CAMELYON16

![Lymph node histology · CAMELYON16](../medministral-site/images/camelyon16-3d925ff2.png)

Which finding is marked by the magenta box on this lymph node histology tile?

`{"answer": "metastatic tumor tissue"}`

[Image source](https://registry.opendata.aws/camelyon/) · Peter Bandi et al. 1399 H&E-stained sentinel lymph node sections of breast cancer patients: the CAMELYON dataset. GigaScience. 2018;7(6):giy065.

### Breast histology · NuCLS

![Breast histology · NuCLS](../medministral-site/images/nucls-9d733bd6.png)

Which cell or nuclear finding is highlighted in this H&E-stained breast carcinoma field?

`{"answer": "tumor cell"}`

[Image source](https://sites.google.com/view/nucls/home) · Amgad et al., NuCLS (GigaScience 2022, doi:10.1093/gigascience/giac037)

## Quick start

Use Linux with Python 3.12 and an NVIDIA GPU that supports BF16. These commands use the CUDA 13.0 PyTorch build. The original evaluation used one H100. No minimum GPU memory has been established.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install transformers==5.24.1 peft==0.22.0 accelerate==1.11.0 pillow==13.0.0 huggingface_hub==1.33.0

hf download andrewslabmd/MedMinistral-3B --local-dir medministral
cd medministral
python run_example.py
```

[The script](https://huggingface.co/andrewslabmd/MedMinistral-3B/blob/main/run_example.py) loads the pinned base revision, attaches the adapter and runs the dermoscopy example with greedy decoding. The saved answer was `{"answer": ["globules", "pigment network"]}`. Output can vary with the runtime.

## Ask your own question

In `run_example.py`, replace the lines that assign `image` and `question`. Keep the system prompt and the image before the question in the user message.

```python
image = Image.open("my_slide.png").convert("RGB")
question = (
    "Which finding is inside the magenta box on this histology tile?\n\n"
    'Return the final label as JSON on its own line, for example {"answer": "tumor tissue"}.'
)
```

Use this prompt with an image that already has a magenta box. For an unmarked image, ask about the whole field. Name the features of interest or specify the objects to count. For multiple labels, request an array. For localization, name the target and request `[x, y, width, height]` in pixels, measured from the top left. Read the final JSON object separately from any preceding explanation.

## Performance

Each of 750 images has one task and one context question. Each of the 1,500 questions counts equally. A context question earns the fraction of its annotated fields answered correctly.

| Model | Task accuracy | Context | Score out of 100 |
|---|---:|---:|---:|
| MedMinistral 3B | 47.47% | 86.41% | 66.94 |
| Ministral 3 3B Instruct | 14.93% | 28.64% | 21.79 |

These are means over three paired passes on one trained checkpoint. Gemma 4 31B IT compared text answers and individual context fields with their references without seeing model names or images. For localization we measured the best intersection over union against the reference box. A value of 0.50 or higher passed. See the [evaluation methods and results](https://github.com/andrewslabmd/halo/tree/work/competition/evidence).

## Training

We paired each of 100,000 images from 274 datasets with a description and a separate question. We rendered marked views before training and used Halo to train on all 200,000 conversations in one epoch.

Checkpoint 6,250 contains 24,707,072 BF16 adapter parameters. Rank-16 LoRA (alpha 32, dropout 0.05) targeted attention and feed-forward projections in the language model. The vision encoder and projector stayed frozen. Training used FSDP2 on eight H100s, a global batch of 32 and cosine decay from a peak learning rate of 0.0001.

## Limitations

**A supplied box can still lead to a wrong answer.** In the [OCT5K example](https://huggingface.co/andrewslabmd/MedMinistral-3B/blob/main/example.png) from [Arikan et al.](https://doi.org/10.5522/04/22128671.v4), the model answered “soft drusen” for the boxed finding. The reference was geographic atrophy. The [original prompt](https://huggingface.co/andrewslabmd/MedMinistral-3B/blob/main/example.json) accompanies the image.

On Eval-1500, the model located 13 of 53 targets. In a dense fluorescence image it counted 153 nuclei against a reference of 126. It can repeat frequent labels and miss abnormalities. Of 750 task prompts, 439 reused training wording on different images. Different frames from the same video can occur across splits. Performance on unfamiliar phrasing and general conversational ability remain uncertain.

## License, citation and resources

The [adapter](https://huggingface.co/andrewslabmd/MedMinistral-3B/blob/main/adapter_model.safetensors) uses [Apache 2.0](https://huggingface.co/andrewslabmd/MedMinistral-3B/blob/main/LICENSE). Source datasets retain their own terms. The [dataset guide](dataset-card.md) links to the complete training and evaluation downloads. See [credits](https://huggingface.co/andrewslabmd/MedMinistral-3B/blob/main/NOTICE) and [BibTeX](https://huggingface.co/andrewslabmd/MedMinistral-3B/blob/main/medministral.bib).

[Training data](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Train) · [Evaluation data](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Eval) · [Reproduction guide](https://github.com/andrewslabmd/halo/tree/work/competition/mmbu/TRAINING.md) · [File checksums](https://huggingface.co/andrewslabmd/MedMinistral-3B/blob/main/SHA256SUMS)
