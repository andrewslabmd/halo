# MedMinistral 3B

We fine-tuned Ministral 3B with Halo to answer questions about biomedical images. On Eval-1500, its score rose from **21.79 to 66.94 out of 100**. On 83 questions about boxed regions, MedMinistral answered 55 correctly, compared with 37 for Claude Opus 5.5, 26 for GPT-6 Astra and 11 for the original Ministral.

[Try MedMinistral](https://medministral.lovable.app/#demo) · [Explore the results](competition/docs/writeup.md) · [Get the adapter](https://huggingface.co/andrewslabmd/MedMinistral-3B)

## Verify the scores

From this checkout, run the following command with Python 3.10 or newer. It checks the recorded grades offline and prints both scores and the gain.

```bash
python competition/evidence/verify.py
```

For fresh inference or training, see the [run guide](competition/mmbu/TRAINING.md) and [data availability](competition/docs/dataset-card.md). Some inputs require separate access from the original publishers.

[Model card](competition/docs/model-card.md) · [Evaluation](competition/evidence/) · [Interactive study source](competition/medministral-site/) · [Dataset credits](competition/mmbu/DATA-SOURCES.md)

## White Circle Halo Competition

[Submission](competition/SUBMISSION.md) · [Manifest](competition/submission.yaml) · [Original Halo competition guide](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/README.md)
