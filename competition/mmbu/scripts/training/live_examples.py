"""Resolve and render the same one-picture conversations that evaluation sends."""

import hashlib
import io
import json
import math
import re
import struct
import zipfile
import zlib
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image

from competition.mmbu.mmbu.collect.archive_media import decode_zip_member
from competition.mmbu.mmbu.collect.fingerprints import fingerprint_bytes
from competition.mmbu.mmbu.common import messages, prompt
from competition.mmbu.mmbu.context_answers import targets
from competition.mmbu.mmbu.figure_cues import figure_text
from competition.mmbu.scripts.overlays.draw_overlays import draw_question_input, read_image
from competition.mmbu.scripts.standardize.image_input import locate_image, open_input
from competition.mmbu.scripts.training.fingerprints import IndexedDevExclusion
from competition.mmbu.scripts.training.leak_check import references
from competition.mmbu.scripts.training.sources import (
    BUCKET,
    description_text,
    input_media,
    key_of,
    question_allowed,
    resolved,
    s3_client,
    same_media,
    sha256,
)

from .paths import DATA_DOCS

TASKS = {
    "whole": "classification",
    "outline": "classification from segmentation",
    "box": "classification from detection",
    "location": "object detection",
    "count": "counting",
}
DESCRIBE = (
    "Describe this image.",
    "What do you see in this image?",
    "Describe what is visible in this image.",
    "What does this image show?",
)
MODELS = {"qwen": "Qwen/Qwen3.5-2B", "ministral": "mistralai/Ministral-3-3B-Instruct-2512-BF16"}
FORMAT = "mmbu-live-training-list-v1"
TEST_SPLITS = {
    "test",
    "test data",
    "testing",
    "test_dataset",
    "test_images",
    "stage1_test",
    "stage2_test_final",
    "stage_2",
    "online challenge",
    "validation testing",
    "ival",
    "crc-val-he-7k",
    "benchmarkdatasets",
}
VALIDATION = {"val", "valid", "validation", "validate", "val_images", "val2017", "tune"}
TEST_EVIDENCE = (
    "patient_level_split",
    "publisher_hf_split",
    "source_splits",
    "publisher_splits",
    "publisher_partitions",
    "publisher_partitions_for_patient",
    "source_collection",
)


def rank(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()[:8], "big")


@lru_cache(maxsize=1)
def split_rules():
    config = json.loads((DATA_DOCS / "official-test-splits.json").read_text())["datasets"]
    rules = {}
    for dataset, entry in config.items():
        rules[dataset] = []
        for rule in entry["rules"]:
            values = set(rule.get("values") or ())
            if "values_file" in rule:
                values.update((DATA_DOCS / rule["values_file"]).read_text().split())
            rules[dataset].append((re.compile(rule["match"]), rule.get("range"), values))
    return rules


def publisher_test(dataset, item, record=None, description=None):
    provenance = (record or {}).get("provenance") or {}
    for pattern, interval, values in split_rules().get(dataset, ()):
        found = pattern.search(item)
        if found:
            value = found.group(1) if pattern.groups else found[0]
            if (
                interval
                and interval[0] <= int(value) <= interval[1]
                or (not interval and (not values or value in values))
            ):
                return True
    if (
        str(provenance.get("original_split")).lower() in TEST_SPLITS
        or provenance.get("publisher_split") == "test"
        or "/test/" in str(provenance.get("partition_member") or "")
        or {"test.csv", "test_2.csv"}.intersection(provenance.get("original_split_files") or ())
    ):
        return True
    desc = description or {}
    split = str(desc.get("original_split")).lower()
    if split in TEST_SPLITS:
        return True
    if desc.get("use_in_training") is False:
        annotation = desc.get("source_annotation") or {}
        if isinstance(annotation, str):
            annotation = json.loads(annotation)
        return split not in VALIDATION or any(
            "test" in json.dumps(src[key]).lower()
            for src in (desc, annotation)
            if isinstance(src, dict)
            for key in TEST_EVIDENCE
            if key in src
        )
    return False


def fit(image):
    """The test draw's 512-pixel fit, including its Qwen patch-aligned reduction for large images."""
    width, height = image.size
    size = image.size
    if width * height > 512**2:
        size = tuple(max(32, round(edge / 32) * 32) for edge in size)
        if math.prod(size) > 512**2:
            scale = math.sqrt(width * height / 512**2)
            size = tuple(max(32, math.floor(edge / scale / 32) * 32) for edge in image.size)
    if max(size) > 512:
        ratio = 512 / max(size)
        size = tuple(max(1, round(edge * ratio)) for edge in size)
    return image if size == image.size else image.resize(size, Image.Resampling.BICUBIC)


def picture_sha256(image):
    return sha256(f"{image.width}x{image.height}:RGB:".encode() + image.convert("RGB").tobytes())


def jpeg(image):
    # Evaluation opens these JPEGs before giving them to the processor. Round-trip in memory.
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=95, subsampling=0)
    return buffer.getvalue()


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def archive_member_record(s3, record):
    """Reads of publisher ZIPs whose stored fingerprint covers the archive, not the selected member."""
    media = []
    for medium in record["media"]:
        p = medium.get("provenance") or {}
        if p.get("fingerprints_scope") != "archive" or "source_zip_header_offset" not in p:
            media.append(medium)
            continue
        offset = p["source_zip_header_offset"]
        key = key_of(medium["uri"])
        with s3.get_object(Bucket=BUCKET, Key=key, Range=f"bytes={offset}-{offset + 29}")["Body"] as body:
            header = body.read()
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            raise ValueError("Missing publisher ZIP member header")
        name_len, extra_len = struct.unpack_from("<HH", header, 26)
        start = offset + 30 + name_len + extra_len
        length = p["source_zip_compressed_size"]
        method = p["source_zip_method"]
        member_size = p["zip_member_size"]
        p = {**p, "zip_data_offset": start, "zip_compressed_length": length, "zip_compression": method}
        if method == zipfile.ZIP_LZMA:
            p["zip_lzma_end_marker"] = bool(p["source_zip_flags"] & 2)
        del p["fingerprints_scope"]
        with s3.get_object(Bucket=BUCKET, Key=key, Range=f"bytes={start}-{start + length - 1}")["Body"] as body:
            decoded = decode_zip_member(body.read(), p, member_size)
        if zlib.crc32(decoded) != int(p["zip_crc32"], 16):
            raise ValueError("Publisher ZIP member CRC differs")
        media.append(
            {**medium, "provenance": p, "fingerprints": {"sha256": sha256(decoded), "size_bytes": member_size}}
        )
    return {**record, "media": media}


def load_picture(s3, record, *, open_picture=open_input):
    if record["source"] == "soop":
        return read_image(s3, record).convert("RGB")
    # Staged inputs already contain the rendered pixels and need no video or DICOM decoders.
    from competition.mmbu.scripts.audit.sample_images import render  # noqa: PLC0415

    return render(s3, record, open_picture=open_picture)


class LeakCheck:
    """Apply leak_check's indexed source and pixel checks to the chosen view and the model's JPEG."""

    def __init__(self, dev_directory, expected_count=3103):
        refs = references(dev_directory, expected_count)
        self.refs_sha256 = sha256(json.dumps(refs, sort_keys=True).encode())
        self.source = IndexedDevExclusion(refs, dev_directory=dev_directory)
        self.pixels = IndexedDevExclusion(refs, dev_directory=dev_directory, media_loader=lambda m: m["payload"])

    def source_copy(self, medium):
        fp = medium.get("fingerprints") or {}
        p = medium.get("provenance") or {}
        frames = (fp.get("image") or {}).get("frames") or []
        if not fp.get("sha256") or p.get("fingerprints_scope") == "archive":
            return False  # the verifier must check the decoded member
        if (
            set(p) & {"tile", "frame_index", "slice_index"}
            or any("pixel_sha256" not in f or "dhash64" not in f for f in frames)
            or locate_image({"media": [medium]}).mode == "zip-member"
        ):
            fp = {"sha256": fp["sha256"]}
        record = {"media": [{**medium, "fingerprints": fp, "kind": "image"}]}
        return self.source.check(record)["status"] == "exclude"

    def pixel_copy(self, payload):
        medium = {
            "media_id": "picture",
            "kind": "image",
            "payload": payload,
            "fingerprints": fingerprint_bytes(payload, image=True),
        }
        return self.pixels.check({"media": [medium]})["status"] == "exclude"


def task_answer(question, before, after):
    answer = question["answer"]
    if question["type"] == "location":
        boxes = answer if isinstance(answer, list) else json.loads(answer)
        nested = bool(boxes) and isinstance(boxes[0], list)
        coordinates = boxes if nested else [boxes]
        if not boxes or any(
            not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) for v in box)
            for box in coordinates
        ):
            raise ValueError("Location target must contain source-pixel boxes")
        sx, sy = after[0] / before[0], after[1] / before[1]

        def fitted(box):
            x, y, w, h = box
            if before == after:
                return box
            return [round(x * sx), round(y * sy), max(1, round(w * sx)), max(1, round(h * sy))]

        answer = [fitted(box) for box in boxes] if nested else fitted(boxes)
    return {"answer": answer}


@dataclass
class Example:
    image: Image.Image
    messages: list
    target: str
    source_size: tuple
    payload: bytes


def render_example(client, record, kind, source, seed, *, original=None, footprints=None):
    original = load_picture(client, archive_member_record(client, record)) if original is None else original
    shown = fit(original)
    if kind in TASKS:
        if not question_allowed(source) or source["type"] != kind:
            raise ValueError("Question is outside the active training kinds")
        if source.get("region_display"):
            shown, text = draw_question_input(
                client, record, source, original, shown=shown, seed=seed, footprints=footprints
            )
        else:
            if source["item_id"] != record["item_id"] or source["input_media_id"] != input_media(record)["media_id"]:
                raise ValueError("Question refers to different input media")
            text = figure_text(source)
        conversation = messages({"task": TASKS[kind], "question": text}, "task", None)
        target = task_answer(source, original.size, shown.size)
    elif kind == "context":
        fields = targets(source)[0]
        if not fields:
            raise ValueError("Context record has no released targets")
        text = prompt("context").replace("{fields}", ", ".join(fields))
        conversation = [
            {"role": "user", "content": [{"type": "image", "image": None}, {"type": "text", "text": text}]}
        ]
        target = {"predicted_metadata": fields}
    elif kind == "description":
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": None},
                    {"type": "text", "text": DESCRIBE[seed % len(DESCRIBE)]},
                ],
            }
        ]
        target = description_text(source)
        if not isinstance(target, str) or not target.strip():
            raise ValueError("Description record has no released text")
    else:
        raise ValueError(f"Unknown example kind: {kind}")
    payload = jpeg(shown)
    with Image.open(io.BytesIO(payload)) as decoded:
        pixels = decoded.convert("RGB")
    return Example(
        pixels,
        conversation,
        target if isinstance(target, str) else json.dumps(target, ensure_ascii=False),
        original.size,
        payload,
    )


def unwrap_question(value):
    return value[0] if isinstance(value, list) else value


class LiveExamples:
    """Map-style dataset; every access loads and renders one source view in memory."""

    def __init__(self, manifest, records, client=None):
        self.rows = manifest["examples"]
        self.seed = manifest["seed"]
        self.records = records
        self._client = client
        self.epoch = 0

    @property
    def client(self):
        if self._client is None:
            self._client = s3_client()
        return self._client

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def resolve_example(self, index):
        row = self.rows[index]
        record = resolved(self.records, row["picture"])
        source = resolved(self.records, row["source"])
        if row["kind"] in TASKS:
            source = unwrap_question(source)
        if (record["source"], record["item_id"]) != (row["dataset"], row["item_id"]):
            raise ValueError("Reference points to a different picture")
        if source["item_id"] != row["item_id"]:
            raise ValueError("Target points to a different picture")
        if row["kind"] in TASKS and row.get("media_question"):
            if not same_media(input_media(record), source["media"]):
                raise ValueError("Question image does not match the selected picture")
            record = {**record, "media": [{**input_media(record), "media_id": source["input_media_id"]}]}
        return record, source

    def load_original(self, index, record, *, open_picture=open_input):
        row = self.rows[index]
        image = load_picture(self.client, record, open_picture=open_picture)
        if picture_sha256(image) != row["picture_sha256"]:
            raise ValueError(f"Source pixels changed since the leakage check: {row['item_id']}")
        return image

    def example(self, index):
        row = self.rows[index]
        record, source = self.resolve_example(index)
        seed = rank(self.seed, self.epoch, row["id"])
        record = archive_member_record(self.client, record)
        image = self.load_original(index, record)
        return render_example(self.client, record, row["kind"], source, seed, original=image)

    def __getitem__(self, index):
        return {"mmbu_example": self.example(index)}
