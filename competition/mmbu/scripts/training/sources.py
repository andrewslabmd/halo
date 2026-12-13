"""Read pinned records from the active question, description and context releases."""

import ast
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import boto3
from botocore.config import Config

from competition.mmbu.scripts.index.s3_ledger import BUCKET, LEDGER, key_of, read_ledger

try:
    from orjson import loads
except ImportError:
    loads = json.loads

from concurrent.futures import ThreadPoolExecutor

from .paths import DATA_DOCS

REVISION = "counting-question-revision"
WORDING = "question-wording-v1"
SHA = re.compile(r"[0-9a-f]{64}")
VIEW_FIELDS = ("tile", "frame_index", "slice_index", "zip_member", "dicom_frame")


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def refs(row, kind):
    return [ref for ref in json.loads(row[kind + "_refs"] or "[]") if ref["state"] == "published"]


def input_media(record):
    media = [m for m in record["media"] if m["role"].split(":", 1)[0] == "input"]
    return media[0] if len(media) == 1 else None


def media_hash(media):
    return (media.get("fingerprints") or {}).get("sha256") or media.get("sha256")


def same_media(first, second):
    if not first or not second or not media_hash(first) or media_hash(first) != media_hash(second):
        return False
    a, b = first.get("provenance") or {}, second.get("provenance") or {}
    return all(a.get(field) == b.get(field) for field in VIEW_FIELDS)


def description_media(row):
    if "description" in row:
        return row["image"] if isinstance(row["image"], dict) else row.get("image_locator")
    return row.get("media")


def description_text(row):
    return row.get("description", row.get("answer"))


def question_allowed(question):
    display = question.get("region_display")
    return display not in {"point", "points"} and (question["type"] != "count" or display in {None, "count-region"})


def s3_client():
    session = boto3.Session(profile_name=os.getenv("MMBU_AWS_PROFILE"))
    if (
        not os.getenv("AWS_ACCESS_KEY_ID")
        and not os.getenv("MMBU_AWS_PROFILE")
        and "agents" in session.available_profiles
    ):
        session = boto3.Session(profile_name="agents")
    return session.client(
        "s3",
        region_name="us-east-1",
        config=Config(max_pool_connections=40, retries={"mode": "standard", "max_attempts": 7}),
    )


def object_ref(obj):
    return {"key": obj["key"] if "key" in obj else key_of(obj["uri"]), "sha256": obj["sha256"]}


def row_ref(obj, line):
    return {**obj, "line": line}


def ref_payload(ref):
    return ref["key"], ref["sha256"], ref.get("offset"), ref.get("size")


class Sources:
    def __init__(self, cache, client=None):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        if not BUCKET and client is None:
            raise ValueError("The live source reader needs a source release with a configured bucket")
        self.client = client or s3_client()
        self.archives = {}
        self.document = lru_cache(maxsize=360)(self.document)
        self.archive_index = lru_cache(maxsize=12)(self.archive_index)

    def get(self, key, **options):
        with self.client.get_object(Bucket=BUCKET, Key=key, **options)["Body"] as stream:
            return stream.read()

    def ledger(self):
        payload = self.get(LEDGER)
        _, rows = read_ledger(payload)
        live = [row for row in rows if row["status"] == "live"]
        pin = json.loads((DATA_DOCS / "current-question-release.json").read_text())
        for row in live:
            expected = pin["datasets"].get(row["dataset"])
            if expected and [r.get("sha256") for r in refs(row, "question")] != [expected]:
                raise ValueError(f"Active question release differs for {row['dataset']}")
        return sha256(payload), live

    def document(self, key, sha=None, etag=None):
        payload = self.get(key, **({"IfMatch": etag} if etag else {}))
        if sha and sha256(payload) != sha:
            raise ValueError(f"Manifest SHA-256 differs: {key}")
        return loads(payload)

    def manifest(self, ref):
        return self.document(ref["key"], ref.get("sha256"), ref.get("etag"))

    def context(self, live):
        pin = json.loads((DATA_DOCS / "current-context-release.json").read_text())["inventory"]
        for row in live:
            if [(r["key"], r["sha256"]) for r in refs(row, "context")] != [(pin["key"], pin["sha256"])]:
                raise ValueError(f"{row['dataset']} differs from the checked-in context release")
        return pin, self.manifest(pin)["datasets"]

    @contextmanager
    def object_stream(self, key, offset, size):
        if offset is not None and key in self.archives:
            with self.archives[key].open("rb") as source:
                source.seek(offset)
                left = size

                def read(length):
                    nonlocal left
                    chunk = source.read(min(left, length))
                    left -= len(chunk)
                    return chunk

                yield read
            return
        params = {"Range": f"bytes={offset}-{offset + size - 1}"} if offset is not None else {}
        with self.client.get_object(Bucket=BUCKET, Key=key, **params)["Body"] as source:
            yield source.read

    def compressed(self, key, sha, offset=None, size=None):
        if not SHA.fullmatch(sha):
            raise ValueError(f"Invalid hash for {key}")
        path = self.cache / sha
        if path.exists():
            return path
        with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as temp:
            temporary = Path(temp.name)
            digest = hashlib.sha256()
            try:
                with self.object_stream(key, offset, size) as read:
                    for chunk in iter(lambda: read(2**20), b""):
                        digest.update(chunk)
                        temp.write(chunk)
                if digest.hexdigest() != sha:
                    raise ValueError(f"Object SHA-256 differs: {key}")
                temp.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return path

    def records(self, ref, lines=None):
        path = self.compressed(*ref_payload(ref))
        with path.open("rb") as raw:
            if hashlib.file_digest(raw, "sha256").hexdigest() != ref["sha256"]:
                raise ValueError(f"Cached object SHA-256 differs: {ref['key']}")
            raw.seek(0)
            with io.BufferedReader(gzip.GzipFile(fileobj=raw), buffer_size=2**20) as stream:
                last = max(lines) if lines else None
                for line, payload in enumerate(stream):
                    if lines is None or line in lines:
                        yield line, loads(payload)
                    if line == last:
                        break

    def descriptions(self, row):
        for ref in refs(row, "description"):
            manifest = self.manifest(ref)
            if manifest["dataset"] != row["dataset"] or manifest["kind"] != "description":
                raise ValueError(f"Wrong description manifest: {ref['key']}")
            for obj in manifest["objects"]:
                yield object_ref(obj)

    def archive_index(self, sha):
        path = self.cache.parent / "archives" / f"{sha}.tar"
        if not path.is_file():
            raise FileNotFoundError(f"Missing verified question archive {path}. Run the list builder's archive step.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Archive SHA-256 differs: {path}")
        with tarfile.open(path) as archive:
            return {m.name: (m.offset_data, m.size) for m in archive if m.isfile()}

    def archive_members(self, dataset, ref):
        # Member content is pinned by the replay index; archive offsets by the ledger-pinned TAR.
        index = self.document(ref["selection_key"])["datasets"][dataset]["verified_shards"]
        if isinstance(index, str):
            index = ast.literal_eval(index)
        members = self.archive_index(ref["sha256"])
        for shard in index:
            if shard["questions"]:
                offset, size = members[f"{ref['member_directory']}/{shard['question_file']}"]
                locator = ("shard", shard["source_record_shard"], shard["source_sha256"])
                yield (
                    {"key": ref["key"], "sha256": shard["question_file_sha256"], "offset": offset, "size": size},
                    locator,
                )

    def question_files(self, dataset, reference, *, drop_counts=False):
        form = reference["format"]
        if form == WORDING:
            manifest = self.manifest(reference)
            if (
                manifest["format"] != WORDING
                or manifest["dataset"] != dataset
                or sum(manifest["counts"].values()) != reference["records"]
                or sum(obj["records"] for obj in manifest["objects"]) != reference["records"]
            ):
                raise ValueError(f"Question wording manifest differs from ledger for {dataset}")
            for obj in manifest["objects"]:
                yield object_ref(obj), obj["locator"], "revision"
        elif form == REVISION:
            manifest = self.manifest(reference)
            if (manifest["format"], manifest["dataset"], sum(manifest["counts"].values())) != (
                REVISION,
                dataset,
                reference["records"],
            ):
                raise ValueError(f"Question revision differs from the ledger: {dataset}")
            for parent in manifest["parents"]:
                yield from self.question_files(dataset, parent, drop_counts=True)
            if not drop_counts:
                for obj in manifest["objects"]:
                    yield object_ref(obj), None, "revision"
        elif form == "verified-question-archive":
            for obj, locator in self.archive_members(dataset, reference):
                yield obj, locator, "non-count" if drop_counts else "all"
        elif form == "task-supplement-manifest":
            manifest = self.manifest(reference)
            if manifest["dataset"] != dataset:
                raise ValueError(f"Wrong question manifest: {dataset}")
            standard = manifest.get("training_standard")
            locator = ("standard", standard["uri"], standard["sha256"]) if standard else None
            yield object_ref(manifest["questions"]), locator, "non-count" if drop_counts else "all"
        elif form == "jsonl-gzip":
            for obj in self.manifest(reference)["objects"]:
                yield object_ref(obj), ("media", None, None), "non-count" if drop_counts else "all"
        else:
            raise ValueError(f"Unsupported question source: {reference['key']}")

    def questions(self, dataset, reference, context_shards):
        """Read only archive members corresponding to sampled context shards when ancestry is known."""
        files = list(self.question_files(dataset, reference))
        anchored = {shard.get("original_uri", shard["uri"]) for shard in context_shards}
        matches = {loc[1] for _, loc, _ in files if loc and loc[0] == "shard" and loc[1] in anchored}
        for obj, locator, mode in files:
            if matches and locator and locator[0] == "shard" and locator[1] not in matches:
                continue
            for line, value in self.records(obj):
                question, site = value if mode == "revision" else (value, locator)
                if question["dataset"] != dataset:
                    raise ValueError(f"Question source differs from dataset: {dataset}")
                if not question_allowed(question) or (mode == "non-count" and question["type"] == "count"):
                    continue
                source_row = question.get("source_row")
                if mode != "revision" and isinstance(source_row, dict) and source_row.get("uri"):
                    site = ("shard", source_row["uri"], source_row["sha256"])
                yield row_ref(obj, line), question, site

    def resolve(self, refs_to_load, workers=12):
        """Resolve selected lines in one pass per pinned object, including compressed TAR members."""
        jobs = defaultdict(set)
        for ref in refs_to_load:
            jobs[ref_payload(ref)].add(ref["line"])

        def read(job):
            key, lines = job
            obj = dict(zip(("key", "sha256", "offset", "size"), key, strict=False))
            found = {(key, line): value for line, value in self.records(obj, lines)}
            if len(found) != len(lines):
                raise ValueError(f"Missing selected rows in {key[0]}")
            return found

        found = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for group in executor.map(read, jobs.items()):
                found.update(group)
        return found


def resolved(records, ref):
    return records[ref_payload(ref), ref["line"]]
