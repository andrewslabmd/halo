"""Build a portable row index from the actual sealed training and evaluation releases."""

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from competition.mmbu.eval_data import EVAL_FILE, OVERLAY_FILE, load_release
from competition.mmbu.scripts.release.rebuild import endovis_view, verify_overlay

from .records import (
    EVAL_DIGEST,
    LICENSES,
    MANIFEST_DIGEST,
    PROOF_DIGEST,
    by_dataset,
    eligible,
    packed,
    sha,
    verify,
    write_gzip,
    write_index,
)


def read_sources(review, ledger):
    with ledger.open(encoding="utf-8-sig") as stream:
        credit = {r["dataset"]: r["citation"] for r in csv.DictReader(stream)}
    sources = {}
    for line in review.read_text().splitlines():
        parts = line.split(" | ")
        if not line.startswith("| [") or len(parts) != 7:
            continue
        link, train, evaluation, category, terms, access, _ = parts
        dataset, url = re.fullmatch(r"\| \[([^]]+)\]\((.+)\)", link).groups()
        if dataset == "oct5k":
            url = "https://doi.org/10.5522/04/22128671.v4"
        license_name = terms[1:].split("]")[0]
        if dataset in sources or urlsplit(url).scheme not in ("https", "http") or urlsplit(url).username:
            raise ValueError(f"Invalid source entry for {dataset}")
        row = {
            "dataset": dataset,
            "publisher": url,
            "access": access,
            "citation": credit[dataset],
            "picture_class": category,
            "terms": license_name,
            "license_url": LICENSES.get(license_name, ""),
            "train": int(train.replace(",", "")),
            "eval": int(evaluation.replace(",", "")),
        }
        if row["license_url"] and not row["citation"]:
            raise ValueError(f"Missing attribution for {dataset}")
        packed(row)
        sources[dataset] = row
    return sources


def source_record(picture, source):
    media = picture["source_media"]
    item = picture["item_id"]
    _, version, native = item.split(":", 2)
    if not native or not version or not re.fullmatch("[0-9a-f]{64}", media["sha256"] or ""):
        raise ValueError(f"Missing source locator for {item}")
    if picture["dataset"] == "endovis2018":
        native_path = str(Path(native).parent / "left_frames" / Path(native).name)
    else:
        native_path = media["view"].get("zip_member") or (
            media["media_id"] if media["media_id"] != "input" else native
        )
    return {
        "item_id": item,
        "dataset": picture["dataset"],
        "publisher": source["publisher"],
        "version": version,
        "native_id": native,
        "source_path_or_id": native_path,
        "view": media["view"],
        "media_sha256": media["sha256"],
        "rgb_sha256": picture["rgb_sha256"],
    }


def evaluation_rows(bundle, output, sources, release, fetch):
    pictures = {p["picture_id"]: p for p in release["pictures"]}
    with gzip.open(bundle / OVERLAY_FILE, "rt") as stream:
        overlays = json.load(stream)
    root = output / "eval"
    (root / "images").mkdir(exist_ok=True, parents=True)
    included, marks, rows = [], {}, []
    context_digests = {}
    for row in release["rows"]:
        pic = pictures[row["picture_id"]]
        source = sources[row["dataset"]]
        hosted = eligible(source)
        index = {
            **source_record(pic, source),
            "id": row["id"],
            "picture_id": row["picture_id"],
            "split": "eval",
            "kind": row["kind"],
            "seed": release["seed"],
            "image_sha256": row["image_sha256"],
            "source_size": row["source_size"],
            "shown_size": row["shown_size"],
            "image_status": "included" if hosted else "publisher_unverified",
            "answer_status": "included" if hosted else "withheld",
        }
        selected = {
            k: row[k]
            for k in (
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
        }
        index["example_sha256"] = sha(packed(selected))
        marked = row["kind"] != "context" and pic["display"] is not None
        index["marked"] = marked
        if marked:
            overlay = overlays.pop(row["id"])
            payload = verify_overlay(row, overlay, release["seed"])
            if hosted:
                packed(overlay["question"])
                marks[row["id"]] = overlay
            if row["dataset"] == "endovis2018":
                index["selector"] = {k: overlay["question"][k] for k in ("id", "rule", "question", "object_id")}
        else:
            payload = verify((bundle / row["image"]).read_bytes(), row["image_sha256"], row["id"])
            if row["kind"] == "context":
                context_digests[pic["picture_id"]] = row["image_sha256"]
        if hosted:
            if row["kind"] == "context":
                (root / row["image"]).write_bytes(payload)
            included.append(selected)
        if row["dataset"] == "endovis2018" and fetch:
            actual, overlay = endovis_view(index)
            if actual != payload or (overlay and verify_overlay(row, overlay, release["seed"]) != payload):
                raise ValueError(f"Publisher reconstruction failed for {row['id']}")
            index["image_status"] = "publisher_verified"
        rows.append(index)
    if overlays or len(context_digests) != 750 or sum(r["marked"] for r in rows) != 209:
        raise ValueError("Evaluation asset inventory changed")
    write_gzip(root / "examples.jsonl.gz", (packed(row) + b"\n" for row in included))
    write_gzip(root / "overlays.json.gz", [json.dumps(marks, sort_keys=True).encode()])
    return rows


def training_rows(document, proof, sources):
    pictures = {p["item_id"]: p for p in proof["training_picture_evidence"]}
    if len(pictures) != 100000 or document["sha256"] != proof["train_manifest_sha256"]:
        raise ValueError("Training proof and selection disagree")
    counts = Counter()
    for i, row in enumerate(document["examples"]):
        pic = pictures[row["item_id"]]
        if pic["dataset"] != row["dataset"] or row["picture_sha256"] != pic["rgb_sha256"]:
            raise ValueError(f"Training picture identity changed at {i}")
        desc = row["kind"] == "description"
        if not desc and pic["kind"] != row["kind"]:
            raise ValueError(f"Training task changed at {i}")
        counts[pic["item_id"], desc] += 1
        yield {
            **source_record(pic, sources[pic["dataset"]]),
            "id": row["id"],
            "kind": row["kind"],
            "position": i,
            "split": "train",
            "seed": document["seed"],
            "image_sha256": pic["clean_jpeg_sha256"] if desc else pic["task_jpeg_sha256"],
            "marked": not desc and pic["clean_jpeg_sha256"] != pic["task_jpeg_sha256"],
            "image_status": "publisher_unverified",
            "answer_status": "withheld",
        }
    if len(counts) != 200000 or set(counts.values()) != {1}:
        raise ValueError("Expected one description and one second question per training picture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "proof", "eval", "review", "ledger", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--verify-endovis", action="store_true")
    args = parser.parse_args()
    sources = read_sources(args.review, args.ledger)
    with args.proof.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != PROOF_DIGEST:
            raise ValueError("Training evidence hash changed")
    with gzip.open(args.proof) as file:
        proof = json.load(file)
    for path, expected in (
        (args.train, MANIFEST_DIGEST),
        (args.eval / EVAL_FILE, EVAL_DIGEST),
        (args.ledger, proof["training_build_ledger_sha256"]),
    ):
        verify(path.read_bytes(), expected, path.name)
    _, release = load_release(str(args.eval))
    evaluation = evaluation_rows(args.eval, args.output, sources, release, args.verify_endovis)
    write_index(
        args.output,
        "eval",
        sources,
        evaluation,
        {
            "original_manifest_sha256": EVAL_DIGEST,
            "verified_context_images": 750,
            "verified_marked_views": 209,
        },
    )
    with gzip.open(args.train) as file:
        document = json.load(file)
    train = list(training_rows(document, proof, sources))
    for key in ("item_id", "rgb_sha256", "image_sha256"):
        if {r[key] for r in evaluation}.intersection(r[key] for r in train):
            raise ValueError(f"Training and evaluation intersect on {key}")
    if len(set(by_dataset(train)) | set(by_dataset(evaluation))) != len(sources) or len(sources) != 279:
        raise ValueError("Expected the 279 contributing sources")
    write_index(
        args.output,
        "train",
        sources,
        train,
        {
            "original_manifest_sha256": MANIFEST_DIGEST,
            "original_overlap_proof_sha256": PROOF_DIGEST,
            "eval_overlap_id_rgb_jpeg": 0,
        },
    )


if __name__ == "__main__":
    main()
