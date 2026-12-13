"""Check a release or reconstruct the complete inputs for the original evaluator and trainer."""

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from competition.mmbu.eval_data import EVAL_FILE, OVERLAY_FILE, hub_ref, image_path, iter_inputs, load_release
from competition.mmbu.scripts.release.rebuild import verify_overlay
from competition.mmbu.scripts.training.live_examples import FORMAT as LIST_FORMAT

from .export_train import SCHEMA, digest
from .records import packed, sha, verify, write_gzip

ROW_FIELDS = (
    "id",
    "item_id",
    "dataset",
    "picture_id",
    "kind",
    "task_kind",
    "question_id",
    "image",
    "image_sha256",
    "source_size",
    "shown_size",
    "messages",
    "answer",
)


def resolve(location):
    root = Path(location)
    if root.is_dir():
        return root
    repo, revision = hub_ref(location)
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Supply a local directory or org/repo@commit with the entire revision")
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - optional for local releases

    return Path(snapshot_download(repo, repo_type="dataset", revision=revision, token=False))


def read_index(root):
    report = json.loads((root / "coverage.json").read_bytes())
    for name, field in (("sources.csv", "sources_sha256"), ("index.jsonl.gz", "index_sha256")):
        verify((root / name).read_bytes(), report[field], name)
    if "conversations_sha256" in report:
        for name, field in (
            ("conversations.jsonl.gz", "conversations_sha256"),
            ("caption-credits.csv", "caption_credits_sha256"),
        ):
            verify((root / name).read_bytes(), report[field], name)
    with gzip.open(root / "index.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    split = report["split"]
    with (root / "sources.csv").open(encoding="utf-8") as file:
        counts = {r["dataset"]: int(r[split]) for r in csv.DictReader(file)}
    if len(rows) != report["rows"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or repeated question IDs")
    if Counter(r["dataset"] for r in rows) != counts or {r["split"] for r in rows} != {split}:
        raise ValueError("Release source counts disagree")
    return report, rows


def read_eval(root):
    if (root / EVAL_FILE).is_file():
        _, document = load_release(str(root))
        rows = document["rows"]
        overlays = root / OVERLAY_FILE
    else:
        with gzip.open(root / "examples.jsonl.gz", "rt", encoding="utf-8") as stream:
            rows = list(map(json.loads, stream))
        overlays = root / "overlays.json.gz"
    with gzip.open(overlays, "rt", encoding="utf-8") as file:
        marks = json.load(file)
    examples = {r["id"]: {k: r[k] for k in ROW_FIELDS} for r in rows}
    if len(examples) != len(rows):
        raise ValueError("Repeated evaluation example")
    return examples, marks


def prepare_eval(root, rows, supplement=None, output=None):
    public, marks = read_eval(root)
    if public.keys() != {r["id"] for r in rows if r["image_status"] == "included"}:
        raise ValueError("Image-linked evaluation examples differ from declared coverage")
    if marks.keys() != {r["id"] for r in rows if r["id"] in public and r["marked"]}:
        raise ValueError("Evaluation marks differ from declared coverage")
    extra, other_marks = read_eval(supplement) if supplement else ({}, {})
    (seed,) = {r["seed"] for r in rows}
    found, pictures, overlays, images = [], {}, {}, {}
    for entry in rows:
        key = entry["id"]
        if key not in public and key not in extra:
            continue
        row = public[key] if key in public else extra[key]
        verify(packed(row), entry["example_sha256"], key)
        pic = pictures.setdefault(
            row["picture_id"],
            {
                "picture_id": row["picture_id"],
                "item_id": row["item_id"],
                "dataset": row["dataset"],
                "display": None,
            },
        )
        if entry["marked"]:
            overlay = marks[key] if key in public else other_marks[key]
            verify_overlay(row, overlay, seed)
            overlays[key] = overlay
            pic["display"] = overlay["question"]["region_display"]
        else:
            path = image_path(row["image"])
            payload = ((root if key in public else supplement) / path).read_bytes()
            images[path] = verify(payload, row["image_sha256"], key)
        found.append(row)
    if output:
        if len(found) != len(rows) or len(rows) != 1500:
            raise ValueError(f"Missing {len(rows) - len(found)} evaluation rows. Complete all 1,500 before scoring.")
        document = {"rows": found, "pictures": list(pictures.values()), "seed": seed}
        (output / "images").mkdir(parents=True, exist_ok=True)
        for path, payload in images.items():
            (output / path).write_bytes(payload)
        write_gzip(output / OVERLAY_FILE, [json.dumps(overlays, sort_keys=True).encode()])
        write_gzip(output / EVAL_FILE, [packed(document)])
        _, release = load_release(str(output))
        if sum(1 for _ in iter_inputs(release, output)) != len(found):
            raise ValueError("Prepared evaluation input count changed")
    return {
        "rows_verified": len(found),
        "pictures_verified": len(pictures),
        "marked_views": len(overlays),
        "rows_missing": len(rows) - len(found),
    }


def list_document(entries, split_digest):
    examples = [
        {
            "dataset": r["dataset"],
            "item_id": r["item_id"],
            "id": r["id"],
            "kind": r["kind"],
            "picture_sha256": r["rgb_sha256"],
            "picture": {"id": r["item_id"]},
        }
        for r in entries
    ]
    document = {
        "format": LIST_FORMAT,
        "size": len(entries),
        "examples": examples,
        "seed": entries[0]["seed"],
        "cap": max(Counter(r["dataset"] for r in entries).values()),
        "test_pool_sha256": split_digest,
    }
    return {**document, "sha256": sha(packed(document))}


def prepare_train(root, rows, supplement=None, output=None):
    if any(i != row["position"] for i, row in enumerate(rows)):
        raise ValueError("Training order differs from the sealed positions")
    available = {r["position"] for r in rows if r["image_status"] == "included"}
    if not available and not supplement:
        if output:
            raise ValueError("Training assets have not been provided")
        return {"rows_verified": 0, "rows_missing": len(rows)}
    db = root / "pictures.sqlite"
    if supplement:
        db = supplement / "pictures.sqlite"
    if not supplement and digest(db) != json.loads((root / "coverage.json").read_bytes())["pictures_sha256"]:
        raise ValueError("Published database checksum changed")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        supplied = set()
        for pos, uid, item, rgb, data, conversation in conn.execute(
            "SELECT e.position,e.id,e.item,p.pixel_sha256,coalesce(e.marked_jpeg,p.clean_jpeg),e.conversation "
            "FROM examples e JOIN pictures p ON e.item=p.item"
        ):
            row = rows[pos]
            if (row["id"], row["item_id"], row["rgb_sha256"]) != (uid, item, rgb) or pos in supplied:
                raise ValueError(f"Training identity changed at position {pos}")
            supplied.add(pos)
            verify(data, row["image_sha256"], uid)
            verify(conversation, row["conversation_sha256"], uid)
        if supplied != (set(range(len(rows))) if supplement else available):
            raise ValueError("Training assets differ from declared coverage")
        if output:
            if len(supplied) != len(rows) or len(rows) != 200000:
                raise ValueError(
                    f"Missing {len(rows) - len(supplied)} training rows. Prepare the full set before training."
                )
            split = root / "splits.json"
            if split.is_file():
                expected = json.loads((root / "coverage.json").read_bytes()).get("splits_sha256")
                if expected:
                    verify(split.read_bytes(), expected, split.name)
                split_digest = json.loads(split.read_bytes())["holdout_manifest_sha256"]
                if not re.fullmatch("[0-9a-f]{64}", split_digest):
                    raise ValueError("Invalid holdout manifest hash")
            else:
                split_digest = sha((supplement / "docs/data/test-set-groups.json").read_bytes())
            document = list_document(rows, split_digest)
            output.mkdir(parents=True, exist_ok=True)
            target = output / "pictures.sqlite"
            if target.exists():
                raise FileExistsError(target)
            if (supplement / "holdout.zip").is_file():
                # Restored databases already have the release schema and are read-only during training.
                metadata = dict(conn.execute("SELECT name,value FROM metadata"))
                if metadata.get("list_sha256") != document["sha256"]:
                    raise ValueError("The restored training order differs")
                try:
                    os.link(db, target)
                except OSError:
                    shutil.copyfile(db, target)
                write_gzip(output / "train.json.gz", [packed(document)])
                return {"rows_verified": len(supplied), "rows_missing": 0}
            with closing(sqlite3.connect(target)) as dest:
                dest.executescript(SCHEMA)
                dest.executemany(
                    "INSERT INTO pictures VALUES(?,?,?,?,?,?)",
                    conn.execute("SELECT item,pixel_sha256,width,height,clean_jpeg,clean_sha256 FROM pictures"),
                )
                dest.executemany(
                    "INSERT INTO examples VALUES(?,?,?,?,?,?,?)",
                    conn.execute(
                        "SELECT position,id,item,marked_jpeg,jpeg_sha256,conversation,conversation_sha256 FROM examples"
                    ),
                )
                meta = dict(conn.execute("SELECT name,value FROM metadata"))
                meta["list_sha256"] = document["sha256"]
                dest.executemany("INSERT INTO metadata VALUES(?,?)", meta.items())
                dest.commit()
            write_gzip(output / "train.json.gz", [packed(document)])
    return {"rows_verified": len(supplied), "rows_missing": len(rows) - len(supplied)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--supplement", type=Path, help="Local complete evaluation bundle or staged training directory"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-available", action="store_true")
    mode.add_argument("--output", type=Path, help="New directory for complete inputs")
    args = parser.parse_args()
    root = resolve(args.data)
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    report, rows = read_index(root)
    prepare = {"train": prepare_train, "eval": prepare_eval}[report["split"]]
    result = prepare(root, rows, args.supplement, args.output)
    if "conversations_sha256" in report:
        result.update(
            questions_included=report["questions_included"],
            answers_included=report["local_answers_by_row"]["included"],
        )
    print(json.dumps({"split": report["split"], "rows_indexed": len(rows), **result}, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
