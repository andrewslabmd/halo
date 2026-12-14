# MedMinistral 3B

We fine-tuned Ministral 3B with Halo to answer questions about biomedical images. On Eval-1500, its score rose from **21.79 to 66.94 out of 100**. On 83 questions about boxed regions, MedMinistral answered 55 correctly, compared with 37 for Claude Opus 5.5, 26 for GPT-6 Astra and 11 for the original Ministral.

[Try MedMinistral](https://medministral.lovable.app/#demo) · [Explore the results](competition/docs/writeup.md) · [Get the adapter](https://huggingface.co/andrewslabmd/MedMinistral-3B)

## Verify the scores

Use the `work` branch of [andrewslabmd/halo](https://github.com/andrewslabmd/halo/tree/work). From the repository root, run this command with Python 3.10 or newer to check the recorded grades offline.

```bash
python competition/evidence/verify.py
```

## Run MedMinistral

- [Evaluate the model](competition/mmbu/TRAINING.md#inputs) with [Eval-1500](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Eval). One ZIP contains all 750 images, their marked views and 1,500 questions with answers.
- [Reproduce training](competition/mmbu/TRAINING.md#training-inputs) with [MedMinistral-Train](https://huggingface.co/datasets/andrewslabmd/MedMinistral-Train). The six image archives cover 100,000 images and 30,000 marked views. The [dataset guide](competition/docs/dataset-card.md) pairs them with the 200,000 training examples.

[Model card](competition/docs/model-card.md) · [Evaluation](competition/evidence/) · [Interactive study source](competition/medministral-site/) · [Dataset credits](competition/mmbu/DATA-SOURCES.md)

## White Circle Halo Competition

[Submission](competition/SUBMISSION.md) · [Manifest](competition/submission.yaml) · [Original Halo competition guide](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/README.md)
