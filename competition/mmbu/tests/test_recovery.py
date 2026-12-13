"""Self-contained recovery checks with generated pixels and annotations."""

import gzip
import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest
from PIL import Image

from competition.mmbu.scripts.release import restore
from competition.mmbu.scripts.release.export_train import SCHEMA, digest
from competition.mmbu.scripts.release.records import sha
from competition.mmbu.scripts.training.live_examples import jpeg, picture_sha256


def raster(tmp_path):
    image = Image.new("RGB", (40, 36), "purple")
    r = {
        "dataset": "source",
        "source_path_or_id": "sample.png",
        "item_id": "frame",
        "id": "row",
        "source_size": list(image.size),
        "rgb_sha256": picture_sha256(image),
        "image_sha256": sha(jpeg(image)),
        "split": "train",
        "image_status": "publisher_unverified",
        "marked": False,
    }
    (tmp_path / "source").mkdir()
    image.save(tmp_path / "source/sample.png")
    return r, image


def test_source_raster_checks_original_and_rendered_pixels(tmp_path):
    r, image = raster(tmp_path)
    assert restore.rendered(tmp_path, r) == jpeg(image)
    with pytest.raises(ValueError, match="source view"):
        restore.rendered(tmp_path, {**r, "rgb_sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        restore.rendered(tmp_path, {**r, "image_sha256": "0" * 64})
    with pytest.raises(FileNotFoundError):
        restore.original_path(tmp_path, {**r, "source_path_or_id": "../../image.png"})


def test_box_reconstructed_from_source_geometry(tmp_path):
    r, image = raster(tmp_path)
    r.update(kind="box", seed=11)
    folder = tmp_path / "marks"
    folder.mkdir()
    qid = "0" * 64
    (folder / (qid + ".json")).write_text("[2,3,7,5]")
    area = Image.new("L", image.size)
    area.paste(255, (2, 3, 9, 8))
    mark = {
        "display": "box",
        "question": "What is in the box?",
        "shape": "box",
        "id": qid,
        "mask_sha256": sha(area.tobytes()),
        "style": {},
    }
    overlay = restore.overlay(tmp_path, r, mark)
    data, _ = restore.marked_jpeg(image, overlay, 11)
    assert data != jpeg(image)
    r["image_sha256"] = sha(data)
    area.save(folder / (qid + ".png"))
    assert restore.rendered(tmp_path, r, mark) == data
    area.putpixel((0, 0), 255)
    area.save(folder / (qid + ".png"))
    with pytest.raises(ValueError, match="SHA-256"):
        restore.rendered(tmp_path, r, mark)


def test_text_joins_fail_closed(tmp_path):
    row = {"id": "question", "item_id": "picture", "answer_status": "source_only"}
    text = (
        json.dumps(
            {
                "id": "question",
                "item_id": "picture",
                "position": 0,
                "messages": [],
                "answer": None,
                "answer_is_json": False,
            }
        ).encode()
        + b"\n"
    )
    row["text_sha256"] = sha(text)
    (tmp_path / "conversations.jsonl.gz").write_bytes(gzip.compress(text))
    with pytest.raises(ValueError, match="passages"):
        list(restore.conversations(tmp_path, [row], None))
    answers = tmp_path / "passages.jsonl"
    answers.write_text('{"id":"question","answer":"example"}\n')
    assert list(restore.conversations(tmp_path, [row], answers)) == [(row, [], "example")]
    answers.write_text(answers.read_text() * 2)
    with pytest.raises(ValueError, match="repeated"):
        list(restore.conversations(tmp_path, [row], answers))


def test_training_supplement_rebuilds_staged_schema(tmp_path):
    r, image = raster(tmp_path)
    r.update(seed=1, kind="description", conversation_sha256=sha(b'[[], "answer"]'))
    other = {**r, "kind": "context", "id": "other"}
    public = tmp_path / "pictures.sqlite"
    with closing(sqlite3.connect(public)) as db:
        db.executescript(SCHEMA)
    (tmp_path / "splits.json").write_text('{"holdout_manifest_sha256":"sample"}')
    (tmp_path / "holdout.zip").write_bytes(b"test")
    output = tmp_path / "output"
    output.mkdir()
    rows = [other, r]
    with patch.object(restore, "Holdout"):
        restore.training(
            tmp_path,
            tmp_path,
            output,
            {"pictures_sha256": digest(public)},
            rows,
            [(x, [], "answer") for x in rows],
            {},
        )
    with closing(sqlite3.connect(output / "pictures.sqlite")) as db:
        assert db.execute("select count(*) from examples").fetchone()[0] == 2
        assert db.execute("select clean_jpeg from pictures").fetchone()[0] == jpeg(image)
        assert not db.execute("pragma foreign_key_check").fetchall()
