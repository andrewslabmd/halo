"""Collect reference answers on the frozen test."""

import argparse
import json
import sys
import time
from collections import defaultdict
from itertools import islice
from pathlib import Path

from .eval_data import OVERLAY_FILE, load_release, release_assets
from .eval_records import file_hash, read_records, save_json
from .evaluate import ANSWER_BATCH, ANSWER_TOKENS, answer_chats, generate_batches, load_transformers
from .mmbu.common import digest

OPEN = {
    "qwen2": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    "qwen4": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "gemma": ("google/gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767"),
    "medgemma": ("google/medgemma-1.5-4b-it", "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"),
}
API = {"opus": "claude-opus-5-5", "astra": "gpt-6-astra"}
STAGES = ("marked", "pilot", "full")


def select_ids(release, stage):
    rows = release["rows"]
    if stage == "full":
        return [r["id"] for r in rows]
    marked = {p["picture_id"] for p in release["pictures"] if p["display"] is not None}
    first = next(r for r in rows if r["kind"] != "context" and r["picture_id"] in marked)
    groups = defaultdict(list)
    for row in [first, *rows]:
        group = groups[row["kind"]]
        if row["kind"] != "context" and len(group) < 4 and row["picture_id"] not in group:
            group.append(row["picture_id"])
    selected = {key for group in groups.values() for key in group}
    if len(selected) != 20:
        raise ValueError("Need four pictures for each of the five task kinds")
    if stage == "marked":
        selected = {first["picture_id"]}
    return [r["id"] for r in rows if r["picture_id"] in selected]


def collect_open(args, release, assets, info):
    from transformers import set_seed  # noqa: PLC0415 - optional outside GPU jobs

    started = time.monotonic()
    set_seed(info["seed"])
    model, processor = load_transformers(
        info["model"], info["revision"], judging=False, reference=True, token=args.model in {"gemma", "medgemma"}
    )
    settings = {
        "processor": type(processor).__name__,
        "template_sha256": digest(processor.chat_template),
        "image_processor": json.loads(processor.image_processor.to_json_string()),
    }
    processor_path = args.output / "processor.json"
    if processor_path.exists() and json.loads(processor_path.read_text()) != settings:
        raise ValueError("The image processor or chat template changed since the pilot")
    save_json(processor_path, settings)
    stages = STAGES if args.stage == "auto" else [args.stage]
    predictions = args.output / "predictions.jsonl"
    for stage in stages:
        keys = select_ids(release, stage)
        previous = (
            [json.loads(line)["id"] for line in predictions.read_text().splitlines()] if predictions.exists() else []
        )
        if not set(previous) <= set(keys):
            raise ValueError("Saved answers extend beyond the requested stage")
        if previous:
            read_records(predictions, previous)
        pending = set(keys) - set(previous)
        missing = [key for key in keys if key in pending]
        before = time.monotonic()
        with predictions.open("a", encoding="utf-8") as stream:
            chats = islice(answer_chats(release, assets, pending), len(missing))
            generate_batches(
                model,
                processor,
                chats,
                judging=False,
                stream=stream,
                keys=missing,
                reference=True,
                batch_size=args.batch_size,
            )
        records = read_records(predictions, keys)
        elapsed = time.monotonic() - before
        report = {
            "stage": stage,
            "count": len(keys),
            "seconds": elapsed,
            "total_seconds": time.monotonic() - started,
            "batch_size": args.batch_size,
            "reused_answers": len(previous),
            "thinking_toggle": "enable_thinking" in processor.chat_template,
            "input_tokens": sum(r["input_tokens"] for r in records.values()),
            "output_tokens": sum(r["generated_tokens"] for r in records.values()),
            "truncated": sum(r["truncated"] for r in records.values()),
        }
        if stage == "pilot" and missing:
            report["projected_generation_seconds"] = elapsed * len(release["rows"]) / len(missing)
        save_json(args.output / (stage + ".json"), report)
        sys.stderr.write(json.dumps(report) + "\n")
        if (
            args.stage == "auto"
            and stage == "pilot"
            and missing
            and report["projected_generation_seconds"] > args.max_seconds
        ):
            raise RuntimeError("Pilot exceeds generation allowance. Re-evaluate budget before continuing.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*OPEN, *API], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=[*STAGES, "auto"], required=True)
    parser.add_argument("--max-seconds", type=int, help="Maximum projected generation time for an automatic GPU run")
    parser.add_argument("--batch-size", type=int, default=ANSWER_BATCH, help="GPU reference answer batch size")
    parser.add_argument("--budget", type=float, help="Total USD limit across API stages for this model")
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or (args.model in API and args.batch_size != ANSWER_BATCH):
        parser.error("--batch-size must be positive and is only for local references")
    path, release = load_release(args.data)
    assets = release_assets(args.data, path, release)
    model, revision = OPEN[args.model] if args.model in OPEN else (API[args.model], None)
    info = {
        "model": model,
        "revision": revision,
        "seed": 1210,
        "manifest_sha256": file_hash(path),
        "overlay_sha256": file_hash(assets / OVERLAY_FILE),
        "answer_tokens": ANSWER_TOKENS,
        "questions": len(release["rows"]),
        "pictures": len(release["pictures"]),
        "decoding": "greedy, thinking disabled" if args.model in OPEN else "provider controlled, low effort",
        "backend": "checkpoint default" if args.model in OPEN else "direct API, lossless PNG",
    }
    record = args.output / "run.json"
    if record.exists():
        if json.loads(record.read_text()) != info:
            parser.error("The saved model, dataset or inference settings differ")
    else:
        if args.stage != "marked" and args.stage != "auto":
            parser.error("Start with the marked case")
        args.output.mkdir(parents=True, exist_ok=False)
        save_json(record, info)
    if (
        args.stage in ("pilot", "full")
        and not (args.output / (STAGES[STAGES.index(args.stage) - 1] + ".json")).exists()
    ):
        parser.error("The preceding stage must be complete")
    if args.model in OPEN:
        if args.stage == "auto" and not args.max_seconds:
            parser.error("--stage auto requires --max-seconds")
        collect_open(args, release, assets, info)
    else:
        from .frontier import collect_api  # noqa: PLC0415 - comparison-only provider adapters

        if args.stage == "auto" or not args.budget or args.budget < 0:
            parser.error("API runs require --budget and an explicit stage")
        summary = collect_api(args, release, assets, select_ids(release, args.stage))
        sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
