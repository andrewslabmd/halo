"""Read the paired eval release and draw its marks with the MMBU renderer."""

import base64
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .mmbu.common import FIELDS, prompt
from .scripts.overlays.draw_overlays import draw_question_input, question_footprints

SUFFIX = {
    "whole": "single-answer",
    "box": "single-answer",
    "count": "single-answer",
    "outline": "multi-label",
    "location": "detection",
}
EVAL_FILE = "eval-1500.json.gz"
OVERLAY_FILE = "eval-overlays.json.gz"


def hub_ref(location):
    repo, _, revision = location.partition("@")
    if len(repo.split("/")) != 2 or not all(repo.split("/")) or "@" in revision:
        raise ValueError(f"Expected a local path or a Hugging Face org/repo[@revision]: {location}")
    return repo, revision or None


def image_path(value):
    path = Path(value)
    if len(path.parts) != 2 or path.parts[0] != "images" or path.suffix != ".jpg":
        raise ValueError(f"Expected a release JPEG under images/: {value}")
    return path


def load_release(location):
    path = Path(location).expanduser()
    if path.is_dir():
        path /= EVAL_FILE
    if not path.is_file():
        repo, revision = hub_ref(location)
        if not revision:
            raise ValueError("Supply the Hugging Face dataset as org/repo@revision")
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - local manifests need no Hub client

        path = Path(hf_hub_download(repo, EVAL_FILE, repo_type="dataset", revision=revision, token=False))
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        release = json.load(stream)
    rows, pictures = release["rows"], release["pictures"]
    if len(rows) != 1500 or len({row["id"] for row in rows}) != 1500:
        raise ValueError("Expected 1,500 uniquely identified evaluation questions")
    metadata = {picture["picture_id"]: picture for picture in pictures}
    if len(pictures) != 750 or len(metadata) != 750:
        raise ValueError("Expected 750 uniquely identified evaluation pictures")
    pairs = defaultdict(dict)
    for row in rows:
        kind = row["kind"]
        name = "context" if kind == "context" else "task"
        picture_id = row["picture_id"]
        picture = metadata[picture_id]
        if name in pairs[picture_id]:
            raise ValueError(f"Repeated {name} pass for {picture_id}")
        if (row["dataset"], row["item_id"]) != (picture["dataset"], picture["item_id"]):
            raise ValueError(f"Question and picture disagree for {row['id']}")
        path_name = image_path(row["image"])
        if path_name.stem != row["image_sha256"]:
            raise ValueError(f"Image path and fingerprint disagree for {row['id']}")
        image_parts = [part["image"] for msg in row["messages"] for part in msg["content"] if part["type"] == "image"]
        if image_parts != [row["image"]]:
            raise ValueError(f"Expected one matching image in the conversation for {row['id']}")
        if kind == "context":
            if not row["answer"] or not set(row["answer"]) <= set(FIELDS):
                raise ValueError(f"Invalid context targets for {row['id']}")
        elif kind not in SUFFIX:
            raise ValueError(f"Unsupported task kind {kind}")
        pairs[picture_id][name] = row
    if pairs.keys() != metadata.keys() or any(pair.keys() != {"task", "context"} for pair in pairs.values()):
        raise ValueError("Each picture must have one task and one context question")
    return path, release


def release_assets(location, manifest, release):
    required = {r["image"] for r in release["rows"] if r["kind"] == "context"}
    required.add(EVAL_FILE)
    if any(p["display"] is not None for p in release["pictures"]):
        required.add(OVERLAY_FILE)
    if not Path(location).expanduser().exists():
        from huggingface_hub import snapshot_download  # noqa: PLC0415 - local assets need no Hub client

        repo, _ = hub_ref(location)
        # The downloaded manifest's snapshot commit pins the assets even when
        # the argument names a tag or branch that moves during this invocation.
        return Path(
            snapshot_download(
                repo, repo_type="dataset", revision=manifest.parent.name, token=False, allow_patterns=sorted(required)
            )
        )
    return manifest.parent


def png_data(image):
    output = io.BytesIO()
    image.save(output, format="PNG", compress_level=1)
    return base64.b64encode(output.getvalue()).decode("ascii")


def export_overlay(s3, record, question, original, shown):
    """Serialize source-derived footprints and the clean fitted pixels for the public bundle."""
    if record["item_id"] != question["item_id"] or [
        medium["media_id"] for medium in record["media"] if medium["role"] == "input"
    ] != [question["input_media_id"]]:
        raise ValueError("The question and its source image disagree")
    footprints = question_footprints(s3, record, question, original.size, shown.size)
    return {
        "question": question,
        "clean": png_data(shown.convert("RGB")),
        "footprints": [[kind, png_data(area)] for kind, area in footprints],
    }


def open_image(payload, mode):
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert(mode)


def render_task(row, overlay, seed):
    question = overlay["question"]
    if question["id"] != row["question_id"] or question["item_id"] != row["item_id"]:
        raise ValueError(f"Overlay does not belong to task {row['id']}")
    shown = open_image(base64.b64decode(overlay["clean"], validate=True), "RGB")
    if shown.size != tuple(row["shown_size"]):
        raise ValueError(f"Overlay image and reference grid disagree for {row['id']}")
    footprints = [
        (kind, open_image(base64.b64decode(area, validate=True), "L")) for kind, area in overlay["footprints"]
    ]
    record = {"item_id": row["item_id"], "media": [{"role": "input", "media_id": question["input_media_id"]}]}
    marked, text = draw_question_input(
        None, record, question, shown, seed=seed, footprints=footprints, **overlay.get("style", {})
    )
    expected = [part["text"] for part in row["messages"][-1]["content"] if part["type"] == "text"]
    if expected != [text + "\n\n" + prompt(SUFFIX[row["kind"]])]:
        raise ValueError(f"Redrawn question and frozen prompt disagree for {row['id']}")
    output = io.BytesIO()
    marked.save(output, format="JPEG", quality=95, subsampling=0)
    return open_image(output.getvalue(), "RGB")


def iter_inputs(release, assets):
    rows = release["rows"]
    pictures = {p["picture_id"]: p for p in release["pictures"]}
    contexts = {r["picture_id"]: r for r in rows if r["kind"] == "context"}
    marked = {
        r["id"]: pictures[r["picture_id"]]["display"]
        for r in rows
        if r["kind"] != "context" and pictures[r["picture_id"]]["display"] is not None
    }
    overlays = {}
    if marked:
        with gzip.open(assets / OVERLAY_FILE, "rt", encoding="utf-8") as stream:
            overlays = json.load(stream)
    if overlays.keys() != marked.keys():
        raise ValueError("Overlay inputs must cover exactly the marked task rows")
    for row in rows:
        if row["id"] in marked:
            overlay = overlays[row["id"]]
            if overlay["question"]["region_display"] != marked[row["id"]]:
                raise ValueError(f"Wrong overlay display for {row['id']}")
            image = render_task(row, overlay, release["seed"])
        else:
            context = contexts[row["picture_id"]]
            if context["image_sha256"] != row["image_sha256"]:
                raise ValueError(f"Unmarked pass differs from context for {row['id']}")
            payload = (assets / image_path(context["image"])).read_bytes()
            if hashlib.sha256(payload).hexdigest() != context["image_sha256"]:
                raise ValueError(f"Frozen context image changed for {row['id']}")
            image = open_image(payload, "RGB")
            if image.size != tuple(row["shown_size"]):
                raise ValueError(f"Image size differs from release for {row['id']}")
        yield row["messages"], image
