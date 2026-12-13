"""Generate and optionally grade Ministral answers on the frozen Halo evaluation release."""

import argparse
import json
import multiprocessing
import os
import sys
import tempfile
import time
from contextlib import redirect_stdout
from itertools import batched
from pathlib import Path

from competition.evidence.verify import SEEDS

from .eval_data import OVERLAY_FILE, hub_ref, iter_inputs, load_release, release_assets
from .eval_records import file_hash, save_json

BASE = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
BASE_REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
JUDGE = "google/gemma-4-31B-it"
JUDGE_REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"
ANSWER_TOKENS = 2048
JUDGE_TOKENS = 256
ANSWER_BATCH = 16
JUDGE_BATCH = 8  # Static batches share the longest prompt's cache allocation.


def model_ref(location):
    path = Path(location).expanduser()
    if path.is_dir():
        return str(path.resolve()), None
    repo, revision = hub_ref(location)
    return repo, revision or (BASE_REVISION if repo == BASE else None)


def answer_chats(release, assets, selected=None):
    for row, (messages, image) in zip(release["rows"], iter_inputs(release, assets), strict=True):
        if selected is not None and row["id"] not in selected:
            continue
        yield [
            {
                "role": message["role"],
                "content": [
                    {"type": "image", "image": image} if part["type"] == "image" else part
                    for part in message["content"]
                ],
            }
            for message in messages
        ]


def judge_chats(prompts):
    return ([{"role": "user", "content": text}] for text in prompts)


def load_transformers(model_id, revision, *, judging, reference=False, token=False):
    import torch  # noqa: PLC0415 - load in the inference process only
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer  # noqa: PLC0415
    from transformers.utils.peft_utils import find_adapter_config_file  # noqa: PLC0415

    kwargs = {"revision": revision, "token": False}
    adapter = None if judging or reference else find_adapter_config_file(model_id, **kwargs)
    if adapter:
        from peft import PeftModel  # noqa: PLC0415 - only an adapter needs PEFT

        config = json.loads(Path(adapter).read_text())
        base_id = config["base_model_name_or_path"]
        base_revision = config.get("revision") or (BASE_REVISION if base_id == BASE else None)
    else:
        base_id, base_revision = model_id, revision
    if judging:
        processor = AutoTokenizer.from_pretrained(base_id, revision=base_revision, token=False)
    elif reference:
        processor = AutoProcessor.from_pretrained(base_id, revision=base_revision, token=token)
    else:
        processor = AutoProcessor.from_pretrained(base_id, revision=base_revision, token=token, backend="pil")
    model = AutoModelForImageTextToText.from_pretrained(
        base_id,
        revision=base_revision,
        token=token,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, model_id, autocast_adapter_dtype=False, **kwargs)
    return model.eval(), processor


def generate_batches(model, processor, chats, *, judging, stream, keys, reference=False, batch_size=ANSWER_BATCH):
    import torch  # noqa: PLC0415 - load in the inference process only
    from transformers import GenerationConfig  # noqa: PLC0415

    tokenizer = processor if judging else processor.tokenizer
    tokenizer.padding_side = "left"
    stop = model.generation_config
    pad = stop.pad_token_id if stop.pad_token_id is not None else tokenizer.pad_token_id
    if pad is None:
        tokenizer.pad_token = tokenizer.eos_token
        pad = tokenizer.pad_token_id
    settings = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=JUDGE_TOKENS if judging else ANSWER_TOKENS,
        eos_token_id=stop.eos_token_id,
        pad_token_id=pad,
        bos_token_id=stop.bos_token_id,
        use_cache=True,
    )
    keys = iter(keys)
    template_kwargs = {"add_generation_prompt": True, "tokenize": True, "return_dict": True, "return_tensors": "pt"}
    with torch.inference_mode():
        for batch in batched(chats, JUDGE_BATCH if judging else batch_size):
            if judging:
                inputs = tokenizer.apply_chat_template(
                    list(batch),
                    padding=True,
                    enable_thinking=False,
                    **template_kwargs,
                ).to(model.device)
            elif reference:
                inputs = processor.apply_chat_template(
                    list(batch),
                    processor_kwargs={"padding": True},
                    enable_thinking=False,
                    **template_kwargs,
                ).to(device=model.device, dtype=torch.bfloat16)
            else:
                # Pixtral crops the batch tensor back to each original image grid.
                inputs = processor.apply_chat_template(
                    list(batch),
                    processor_kwargs={"padding": True, "images_kwargs": {"do_pad": True}},
                    **template_kwargs,
                ).to(device=model.device, dtype=torch.bfloat16)
            ids = model.generate(**inputs, generation_config=settings)
            generated = ids[:, inputs["input_ids"].shape[-1] :]
            replies = tokenizer.batch_decode(generated, skip_special_tokens=True)
            ends = stop.eos_token_id
            eos = set(ends if isinstance(ends, list) else [ends])
            for raw, tokens, mask in zip(replies, generated.tolist(), inputs["attention_mask"], strict=True):
                end = next((i + 1 for i, token in enumerate(tokens) if token in eos), None)
                record = {
                    "id": next(keys),
                    "raw": raw,
                    "input_tokens": int(mask.sum()),
                    "generated_tokens": end or len(tokens),
                    "truncated": end is None,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
    if next(keys, None) is not None:
        raise ValueError("Too few generated replies")


def generate_stage(output, model_id, revision, seed, judging, release, assets, prompts, keys):
    # The parent reserves stdout for the score. Each stage owns its CUDA
    # context and exits before the next model can allocate GPU memory.
    with redirect_stdout(sys.stderr):
        import torch  # noqa: PLC0415 - load in the inference process only
        from transformers import set_seed  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError("Evaluation requires a CUDA GPU")
        set_seed(seed)
        model, processor = load_transformers(model_id, revision, judging=judging)
        chats = judge_chats(prompts) if judging else answer_chats(release, assets)
        with output.open("x", encoding="utf-8") as stream:
            generate_batches(model, processor, chats, judging=judging, stream=stream, keys=keys)


def run_stage(output, model_id, revision, seed, keys, *, release=None, assets=None, prompts=None):
    child = multiprocessing.get_context("spawn").Process(
        target=generate_stage,
        args=(output, model_id, revision, seed, prompts is not None, release, assets, prompts, keys),
    )
    child.start()
    try:
        child.join()
    finally:
        if child.is_alive():
            child.terminate()
            child.join()
    if child.exitcode != 0:
        raise RuntimeError(f"{model_id} inference exited with status {child.exitcode}")


def run_model(results, path, release, assets, model, seed):
    started = time.monotonic()
    model_id, revision = model_ref(model)
    rows = release["rows"]
    results.mkdir(parents=True, exist_ok=False)
    info = {
        "model": model,
        "revision": revision,
        "seed": seed,
        "questions": len(rows),
        "pictures": len(release["pictures"]),
        "decoding": "greedy",
        "backend": "pil",
    }
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if (Path(model_id) / name).is_file():
            info[name + "_sha256"] = file_hash(Path(model_id) / name)
    if (assets / OVERLAY_FILE).exists():
        info["overlay_sha256"] = file_hash(assets / OVERLAY_FILE)
    save_json(results / "run.json", info)
    run_stage(
        results / "predictions.jsonl",
        model_id,
        revision,
        seed,
        [row["id"] for row in rows],
        release=release,
        assets=assets,
    )
    info["generation_seconds"] = time.monotonic() - started
    info["manifest_sha256"] = file_hash(path)
    info["predictions_sha256"] = file_hash(results / "predictions.jsonl")
    save_json(results / "run.json", info)
    return info


def run_pairs(output, path, release, assets, adapter):
    output.mkdir(parents=True, exist_ok=False)
    summaries = {"base": [], "tuned": []}
    for seed in SEEDS:
        for side, model in (("base", BASE), ("tuned", adapter)):
            summaries[side].append(run_model(output / str(seed) / side, path, release, assets, model, seed))
    return {"predictions": summaries}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Local checkpoint directory or public Hub org/repo[@revision]")
    parser.add_argument(
        "--data", required=True, help="Local eval file/directory or public Hub dataset org/repo@revision"
    )
    parser.add_argument("--seed", type=int, help="Seed for a single model run")
    parser.add_argument("--output", type=Path, help="New directory outside the checkout for per-question evidence")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate the manifest without images or models")
    mode.add_argument("--grade", action="store_true", help="Grade one model and write score.json")
    mode.add_argument("--paired", action="store_true", help="Run base and adapter together at 1210, 1211 and 1212")
    args = parser.parse_args(argv)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    try:
        path, release = load_release(args.data)
        if not args.model:
            parser.error("--model is required")
        model_ref(args.model)
        if args.paired:
            if not args.output or args.seed is not None or args.model.split("@")[0] == BASE:
                parser.error("--paired requires --output and an adapter as --model, with no --seed")
        elif args.seed is None or not 0 <= args.seed < 2**32:
            parser.error("--seed must be between 0 and 4294967295")
    except ValueError as exc:
        parser.error(str(exc))
    rows = release["rows"]
    if args.dry_run:
        info = {"model": args.model, "seed": args.seed, "questions": len(rows), "pictures": len(release["pictures"])}
        sys.stdout.write(
            json.dumps(info | {"datasets": len({row["dataset"] for row in rows}), "status": "valid"}) + "\n"
        )
        return

    assets = release_assets(args.data, path, release)
    if args.paired:
        result = run_pairs(args.output, path, release, assets, args.model)
    else:
        output = args.output or Path(tempfile.mkdtemp(prefix="halo-mmbu-eval-")) / "run"
        result = run_model(output, path, release, assets, args.model, args.seed) | {"output": str(output)}
        if args.grade:
            from competition.evidence.grade import score_model  # noqa: PLC0415 - grading is optional

            with redirect_stdout(sys.stderr):
                result.update(score_model(path, output))
            save_json(output / "score.json", result)
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
