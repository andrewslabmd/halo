"""Release integrity, recovery and redistribution checks on synthetic inputs."""

import gzip
import io
import json
import sqlite3
import zlib

import pytest
from PIL import Image

from competition.mmbu.scripts.release.catalog import source_record
from competition.mmbu.scripts.release.components import decisions, hpa_credit
from competition.mmbu.scripts.release.export_train import details, export_records
from competition.mmbu.scripts.release.prepare import prepare_eval, read_index
from competition.mmbu.scripts.release.rebuild import endovis_view, evaluation_fit, original_view
from competition.mmbu.scripts.release.records import eligible, packed, sha, write_gzip, write_index
from competition.mmbu.scripts.training.live_examples import jpeg, picture_sha256
from competition.mmbu.scripts.training.stage_pictures import SCHEMA


def test_release_removes_lab_storage_and_keeps_publisher_locators():
    medium = {"uri": "s3://example/private", "view": {"frame_index": 7}, "media_id": "input", "sha256": "b" * 64}
    row = source_record(
        {"dataset": "video", "source_media": medium, "item_id": "video:edition:movie.mp4:7", "rgb_sha256": "a" * 64},
        {"publisher": "https://example.org"},
    )
    assert row["native_id"] == "movie.mp4:7" and row["view"] == {"frame_index": 7}
    assert b"private" not in packed(row)
    assert details(
        zlib.compress(
            json.dumps(
                {"locator": {"member": "collect-g7/example", "row": 42, "source_member": "sequence.mha"}}
            ).encode()
        )
    ) == {"row": 42, "source_member": "sequence.mha"}
    for key in ("s3://example", "questions-v3/x", "context-normalized-v1/x"):
        with pytest.raises(ValueError, match="Private"):
            packed({"key": key})


@pytest.mark.parametrize(
    ("policy", "license_name", "allowed"),
    [
        ("Yes", "CC0", True),
        ("Yes, with conditions", "CC BY 4.0", True),
        ("No without permission", "CC0", False),
        ("Yes, with conditions", "CC BY-NC 4.0", False),
        ("Unclear", "CC BY 4.0", False),
        ("Originals only", "CC BY-ND 4.0", False),
    ],
)
def test_distribution_requires_both_class_and_supported_terms(policy, license_name, allowed):
    assert eligible({"picture_class": policy, "terms": license_name}) is allowed


def test_anonymous_publisher_rebuild_requires_correct_original():
    image = Image.effect_noise((832, 704), 45).convert("RGB")
    encoded = io.BytesIO()
    image.save(encoded, format="PNG")
    source = encoded.getvalue()
    item = {
        "split": "eval",
        "item_id": "test",
        "native_id": "test/seq_2/frame101.png",
        "dataset": "endovis2018",
        "media_sha256": sha(source),
        "rgb_sha256": picture_sha256(image),
        "image_sha256": sha(jpeg(evaluation_fit(image))),
    }
    requested = []

    def fetch(name):
        requested.append(name)
        return source

    assert endovis_view(item, fetch)[0] == jpeg(evaluation_fit(image))
    assert requested == ["test/seq_2/left_frames/frame101.png"]
    with pytest.raises(ValueError, match="Wrong source"):
        original_view(source, {**item, "rgb_sha256": "0" * 64})
    with pytest.raises(ValueError, match="Invalid EndoVis"):
        endovis_view({**item, "native_id": "../../frame.png"}, fetch)


def test_pack_excludes_restricted_pictures_and_text_and_checks_all_rows():
    src = sqlite3.connect(":memory:")
    src.executescript(SCHEMA)
    src.executemany("INSERT INTO metadata VALUES(?,?)", [("size", "4"), ("complete", "1")])
    rows = []
    sources = {}
    for dataset, license_name in (("allowed", "CC0"), ("protected", "CC BY-NC 4.0")):
        source = {"picture_class": "Yes, with conditions", "terms": license_name}
        sources[dataset] = source
        data = dataset.encode()
        src.execute(
            "INSERT INTO pictures VALUES(?,?,?,?,?,?,?)",
            (dataset, sha(data), 1, 1, data, sha(data), zlib.compress(b'{"uri":"s3://private"}')),
        )
        for task in ("description", "whole"):
            uid = dataset + ":" + task
            text = json.dumps([[{"role": "user"}], dataset]).encode()
            pos = len(rows)
            src.execute(
                "INSERT INTO examples VALUES(?,?,?,?,?,?,?,?,?,?)",
                (pos, uid, dataset, None, sha(data), text, sha(text), None, None, None),
            )
            rows.append(
                {
                    "dataset": dataset,
                    "kind": task,
                    "id": uid,
                    "item_id": dataset,
                    "image_sha256": sha(data),
                    "rgb_sha256": sha(data),
                    "answer_status": "withheld",
                }
            )
    out = sqlite3.connect(":memory:")
    assert export_records(src, out, rows, sources) == {"allowed": 2}
    assert out.execute("SELECT item FROM pictures").fetchall() == [("allowed",)]
    assert out.execute("SELECT position FROM examples").fetchall() == [(0,), (1,)]
    assert "provenance" not in {v[1] for v in out.execute("PRAGMA table_info(pictures)")}
    assert rows[2]["answer_status"] == "withheld" and rows[0]["answer_status"] == "included"
    src.execute("UPDATE examples SET conversation = X'ff' WHERE position=3")
    with pytest.raises(ValueError, match="SHA-256"):
        export_records(src, sqlite3.connect(":memory:"), rows, sources)


def test_missing_rows_never_produce_a_scoreable_evaluation(tmp_path):
    rows = [
        {
            "id": "one",
            "split": "eval",
            "dataset": "d",
            "item_id": "frame",
            "kind": "box",
            "seed": 1,
            "answer_status": "withheld",
            "image_status": "publisher_unverified",
        }
    ]
    sources = {"d": {"dataset": "d", "picture_class": "Unclear", "eval": 1}}
    write_index(tmp_path, "eval", sources, rows, {})
    folder = tmp_path / "eval"
    write_gzip(folder / "examples.jsonl.gz", [])
    write_gzip(folder / "overlays.json.gz", [b"{}"])
    assert read_index(folder)[1] == rows
    with pytest.raises(ValueError, match="Missing 1 evaluation rows"):
        prepare_eval(folder, rows, output=tmp_path / "prepared")
    assert not (tmp_path / "prepared").exists()
    with gzip.open(folder / "index.jsonl.gz", "wb") as file:
        file.write(b"[]")
    with pytest.raises(ValueError, match="SHA-256"):
        read_index(folder)


def test_component_exceptions_override_general_dataset_terms():
    source = {"dataset": "avt", "picture_class": "Yes, with conditions", "terms": "CC BY 4.0"}
    assert not eligible(source)
    decision = decisions("avt", source, {"train": 568, "eval": 0, "description": 284, "context": 0})
    assert decision["images"] == "Withheld pending scope check"
    assert "KiTS" in decision["exceptions"]
    assert "withheld" in decision["questions"]
    assert eligible({**source, "dataset": "hpa"})


def test_image_credit_reverses_the_hpa_collector_filename():
    row = {
        "native_id": "https:/images/60341/1060_F10_3",
        "source_path_or_id": "60341_1060_F10_3.jpg",
        "item_id": "test",
        "media_sha256": "0" * 64,
    }
    assert hpa_credit(row)["image_url"] == "https://images.proteinatlas.org/60341/1060_F10_3_blue_red_green.jpg"
    with pytest.raises(ValueError, match="accession"):
        hpa_credit({**row, "source_path_or_id": "different.jpg"})
