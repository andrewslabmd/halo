"""Extract the exact one-epoch training pictures and their selected mask footprints."""

import argparse
import gzip
import hashlib
import json
import random
import shutil
import sqlite3
import zlib
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from itertools import islice
from pathlib import Path
from threading import Lock

from competition.mmbu.scripts.overlays.draw_overlays import question_footprints
from competition.mmbu.scripts.standardize.image_input import VIDEO, open_input

from .build_list import validate_manifest
from .live_examples import LiveExamples, archive_member_record, fit, rank, render_example
from .sources import Sources, input_media, sha256
from .staged_examples import FORMAT, StagedExamples

REQUIRED_DATASETS = ("cataracts", "petraw", "pannuke", "pov-surgery")
SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata(name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pictures(
    item TEXT PRIMARY KEY, pixel_sha256 TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
    clean_jpeg BLOB NOT NULL, clean_sha256 TEXT NOT NULL, provenance BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS examples(
    position INTEGER PRIMARY KEY, id TEXT NOT NULL, item TEXT NOT NULL REFERENCES pictures(item),
    marked_jpeg BLOB, jpeg_sha256 TEXT NOT NULL, conversation BLOB NOT NULL, conversation_sha256 TEXT NOT NULL,
    footprint_kinds TEXT, footprint_pixels BLOB, footprint_sha256 TEXT
);
"""


class VideoMembers:
    """Extract each selected native video member once, using the existing range and decoder."""

    def __init__(self, directory):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.locks = defaultdict(Lock)

    @contextmanager
    def open(self, client, picture):
        if picture.format != VIDEO or picture.mode != "zip-range":
            with open_input(client, picture) as stream:
                yield stream
            return
        medium = picture.media
        location = [medium["uri"].split("#", 1)[0], medium["fingerprints"]["sha256"]]
        digest = sha256(json.dumps(location).encode())
        path = self.directory / digest
        with self.locks[digest]:
            if not path.is_file():
                partial = path.with_suffix(".part")
                with open_input(client, picture) as source, partial.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                partial.replace(path)
        with path.open("rb") as stream:
            yield stream


def document_and_evidence(list_path, proof_path):
    list_bytes = list_path.read_bytes()
    document = validate_manifest(json.loads(gzip.decompress(list_bytes)))
    with gzip.open(proof_path, "rt") as stream:
        proof = json.load(stream)
    if (proof["train_file_sha256"], proof["train_manifest_sha256"]) != (sha256(list_bytes), document["sha256"]):
        raise ValueError("The overlap proof belongs to a different training list")
    evidence = {entry["item_id"]: entry for entry in proof["training_picture_evidence"]}
    return document, evidence


def sample_indices(document):
    rng = random.Random(document["seed"])
    groups = defaultdict(list)
    for index, row in enumerate(document["examples"]):
        groups[row["dataset"]].append(index)
    selected = {i for name in REQUIRED_DATASETS for i in rng.sample(groups[name], min(100, len(groups[name])))}
    spread = [i for name, indices in groups.items() if name not in REQUIRED_DATASETS for i in indices]
    selected.update(rng.sample(spread, 240))
    if len(selected) < 500:
        raise ValueError("The verification sample needs at least 500 examples")
    return sorted(selected)


def open_live_examples(document, cache, *, workers, indices=None):
    store = Sources(cache)
    rows = document["examples"] if indices is None else (document["examples"][i] for i in indices)
    refs = [row[key] for row in rows for key in ("picture", "source")]
    return LiveExamples(document, store.resolve(refs, workers=workers), client=store.client)


def extract_picture(live, indices, evidence, videos):
    resolved = [(index, *live.resolve_example(index)) for index in indices]
    index, first_record, _ = resolved[0]
    row = live.rows[index]
    original_record = archive_member_record(live.client, first_record)
    original = live.load_original(index, original_record, open_picture=videos.open)
    expected = evidence[row["item_id"]]
    if expected["rgb_sha256"] != row["picture_sha256"]:
        raise ValueError(f"Picture SHA-256 differs from the overlap proof: {row['item_id']}")
    clean = None
    examples = []
    for index, record, source in resolved:
        current = live.rows[index]
        kind = current["kind"]
        seeded = rank(live.seed, 0, current["id"])
        record = original_record if record is first_record else archive_member_record(live.client, record)
        footprints = None
        shape_names = pixels = footprint_sha = None
        if kind != "description" and source.get("region_display"):
            footprints = list(question_footprints(live.client, record, source, original.size, fit(original).size))
            shape_names = json.dumps([shape for shape, _ in footprints])
            raw = b"".join(area.tobytes() for _, area in footprints)
            pixels = zlib.compress(raw, level=3)
            footprint_sha = sha256(raw)
        example = render_example(live.client, record, kind, source, seeded, original=original, footprints=footprints)
        jpeg_sha = sha256(example.payload)
        expected_sha = expected["clean_jpeg_sha256"] if kind == "description" else expected["task_jpeg_sha256"]
        if jpeg_sha != expected_sha:
            raise ValueError(f"Rendered JPEG differs from the sealed overlap proof: {current['id']}")
        if kind == "description":
            clean = example.payload
        marked_jpeg = None if jpeg_sha == expected["clean_jpeg_sha256"] else example.payload
        conversation = json.dumps((example.messages, example.target), ensure_ascii=False).encode()
        examples.append(
            (
                index,
                current["id"],
                current["item_id"],
                marked_jpeg,
                jpeg_sha,
                conversation,
                sha256(conversation),
                shape_names,
                pixels,
                footprint_sha,
            )
        )
    if clean is None:
        raise ValueError(f"Staging requires the picture's description: {row['item_id']}")
    medium = input_media(original_record)
    provenance = zlib.compress(
        json.dumps(
            {
                "dataset": row["dataset"],
                "picture": row["picture"],
                "uri": medium["uri"],
                "media_id": medium["media_id"],
                "fingerprints": medium.get("fingerprints"),
                "locator": medium.get("provenance"),
                "record_provenance": original_record.get("provenance"),
            },
            ensure_ascii=False,
        ).encode()
    )
    picture = (row["item_id"], row["picture_sha256"], *original.size, clean, expected["clean_jpeg_sha256"], provenance)
    return picture, examples


def extract_pending(live, pending, evidence, videos, workers):
    work = iter(pending)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {
            pool.submit(extract_picture, live, indices, evidence, videos) for indices in islice(work, workers * 2)
        }
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                yield future.result()
                if (indices := next(work, None)) is not None:
                    running.add(pool.submit(extract_picture, live, indices, evidence, videos))


def build(document, evidence, output, cache, workers, sample=None):
    groups = defaultdict(list)
    selected = None if sample is None else {document["examples"][index]["item_id"] for index in sample}
    for index, row in enumerate(document["examples"]):
        if selected is None or row["item_id"] in selected:
            groups[row["item_id"]].append(index)
    metadata = {"format": FORMAT, "list_sha256": document["sha256"], "size": str(document["size"]), "epoch": "0"}
    videos = VideoMembers(output.parent / "video-members")
    with closing(sqlite3.connect(output)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("PRAGMA synchronous = NORMAL")
        db.executescript(SCHEMA)
        saved = dict(db.execute("SELECT name,value FROM metadata"))
        if saved and any(saved.get(key) != value for key, value in metadata.items()):
            raise ValueError("Staging output was created for a different sealed list")
        if not saved:
            db.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
            db.commit()
        done = {item for (item,) in db.execute("SELECT item FROM pictures")}
        pending = [indices for item, indices in groups.items() if item not in done]
        print(f"STAGE_PENDING pictures={len(pending)} complete={len(done)}", flush=True)  # noqa: T201
        if pending:
            live = open_live_examples(
                document, cache, workers=workers, indices=[i for indices in pending for i in indices]
            )
            print("STAGE_RECORDS_READY", flush=True)  # noqa: T201
            results = extract_pending(live, pending, evidence, videos, workers)
            for count, (picture, examples) in enumerate(results, len(done) + 1):
                db.execute("INSERT INTO pictures VALUES (?, ?, ?, ?, ?, ?, ?)", picture)
                db.executemany("INSERT INTO examples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", examples)
                if count % 256 == 0:
                    db.commit()
                if count % 1024 == 0 or count == len(groups):
                    print(f"STAGE_PROGRESS pictures={count}/{len(groups)}", flush=True)  # noqa: T201
            db.commit()

        summary = db.execute(
            """SELECT count(*), COALESCE(sum(length(marked_jpeg)),0), sum(length(conversation)),
                      count(footprint_pixels), COALESCE(sum(length(footprint_pixels)),0) FROM examples"""
        ).fetchone()
        photos = db.execute(
            "SELECT count(*), sum(length(clean_jpeg)), sum(length(provenance)) FROM pictures"
        ).fetchone()
        if sample is None:
            if photos[0] != len(evidence) or summary[0] != document["size"]:
                raise ValueError("Staging did not cover every sealed example")
            with db:
                db.execute("INSERT OR REPLACE INTO metadata VALUES ('complete', '1')")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db.execute("PRAGMA journal_mode = DELETE")
    keys = (
        "examples",
        "marked_jpeg_bytes",
        "conversation_bytes",
        "footprint_rows",
        "footprint_bytes",
        "pictures",
        "clean_jpeg_bytes",
        "provenance_bytes",
    )
    print("STAGE_BUILT " + json.dumps(dict(zip(keys, (*summary, *photos), strict=True))), flush=True)  # noqa: T201


def verify_sample(document, path, cache, workers):
    indices = sample_indices(document)
    chosen = {document["examples"][i]["item_id"] for i in indices}
    subset = {**document, "examples": [row for row in document["examples"] if row["item_id"] in chosen]}
    live = open_live_examples(subset, cache, workers=workers)
    positions = {row["id"]: i for i, row in enumerate(subset["examples"])}
    staged = StagedExamples(document, path)

    def unstaged(index):
        return live.example(positions[document["examples"][index]["id"]])

    digest = hashlib.sha256()
    datasets, kinds = Counter(), Counter()
    with ThreadPoolExecutor(max_workers=min(workers, 8)) as pool:
        for index, original in zip(indices, pool.map(unstaged, indices), strict=True):
            rendered = staged.example(index)
            row = document["examples"][index]
            if (rendered.payload, rendered.target, rendered.messages, rendered.source_size) != (
                original.payload,
                original.target,
                original.messages,
                original.source_size,
            ):
                raise ValueError(f"Staged and unstaged examples differ: {row['id']}")
            digest.update(
                json.dumps(
                    [
                        row["id"],
                        sha256(rendered.payload),
                        sha256(rendered.target.encode()),
                        sha256(json.dumps(rendered.messages, ensure_ascii=False).encode()),
                    ],
                    ensure_ascii=False,
                ).encode()
                + b"\n"
            )
            datasets[row["dataset"]] += 1
            kinds[row["kind"]] += 1
    return {
        "examples": len(indices),
        "datasets": dict(datasets),
        "kinds": dict(kinds),
        "source": "original loader and sealed stage",
        "matching_jpeg_target_messages_sha256": digest.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("build", "verify"))
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--overlap-proof", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    document, evidence = document_and_evidence(args.list, args.overlap_proof)
    if args.operation == "build":
        build(
            document, evidence, args.output, args.cache, args.workers, sample_indices(document) if args.pilot else None
        )
    else:
        if args.pilot:
            parser.error("--pilot is only valid for build")
        proof = verify_sample(document, args.output, args.cache, args.workers)
        print("STAGE_VERIFIED " + json.dumps(proof, sort_keys=True), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
