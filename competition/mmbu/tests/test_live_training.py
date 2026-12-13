import hashlib
import io
import json
import sqlite3
import tarfile
from contextlib import closing
from types import SimpleNamespace

import av
import pytest
import torch
from PIL import Image, ImageDraw
from transformers import Mistral3Config, MistralConfig, PixtralVisionConfig
from transformers.models.mistral3.modeling_mistral3 import Mistral3ForConditionalGeneration, Mistral3Model

from competition.mmbu.scripts.audit.sample_images import _video_rgb
from competition.mmbu.scripts.training import build_list, train
from competition.mmbu.scripts.training.live_examples import fit, picture_sha256, render_example
from competition.mmbu.scripts.training.sources import BUCKET, Sources, sha256
from competition.mmbu.scripts.training.stage_pictures import SCHEMA
from competition.mmbu.scripts.training.staged_examples import FORMAT as STAGED_FORMAT
from competition.mmbu.scripts.training.train import _mistral3_image_features


@pytest.mark.parametrize(
    ("format_name", "colorspace", "color_range", "expected"),
    [
        ("yuvj420p", 5, 2, "914b3185449fbbcc5c5112c6eace88fc3752ae1c068c638da695f9a9e284b094"),
        ("yuv420p", 2, 0, "0f7cb64a637a4b77b6dcea8465330202354ce303245590e2eb7839602650587a"),
        ("yuv420p", 1, 1, "c78895c5a7fc82507de3dcc9fc649dbc3dc9a6414f61dce9588dad386300fee5"),
    ],
)
def test_sealed_video_rgb(format_name, colorspace, color_range, expected):
    frame = av.VideoFrame(16, 4, format_name)
    frame.colorspace = colorspace
    frame.color_range = color_range
    for index, plane in enumerate(frame.planes):
        pixels = bytearray(plane.buffer_size)
        for row in range(plane.height):
            for col in range(plane.width):
                pixels[row * plane.line_size + col] = (19 * index + 37 * row + 53 * col) % 256
        plane.update(pixels)
    assert hashlib.sha256(_video_rgb(frame).tobytes()).hexdigest() == expected


def test_ministral_single_image_patch_keeps_its_axis(monkeypatch):
    text = MistralConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    vision = PixtralVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        head_dim=8,
        num_attention_heads=2,
        image_size=56,
        patch_size=14,
    )
    model = Mistral3ForConditionalGeneration(
        Mistral3Config(text_config=text, vision_config=vision, image_token_id=8, spatial_merge_size=2)
    )
    one_patch = (torch.zeros(1, 3, 28, 28), torch.tensor([[28, 28]]))
    four_patches = (torch.zeros(1, 3, 56, 56), torch.tensor([[56, 56]]))
    with torch.no_grad():
        usual = model.model.get_image_features(*four_patches).pooler_output[0]
        monkeypatch.setattr(Mistral3Model, "get_image_features", _mistral3_image_features)
        single = model.model.get_image_features(*one_patch).pooler_output[0]
        assert single.shape == (1, text.hidden_size)
        torch.testing.assert_close(
            model.model.get_image_features(*four_patches).pooler_output[0], usual, rtol=0, atol=0
        )

    input_ids = torch.tensor([[3, 8, 4]])
    loss = model(input_ids=input_ids, pixel_values=one_patch[0], image_sizes=one_patch[1], labels=input_ids).loss
    loss.backward()
    assert torch.isfinite(loss)


def test_download_and_verify_question_archive(tmp_path):
    archive = io.BytesIO()
    payload = b"question records"
    with tarfile.open(fileobj=archive, mode="w") as bundle:
        member = tarfile.TarInfo("questions.jsonl.gz")
        member.size = len(payload)
        bundle.addfile(member, io.BytesIO(payload))
    raw = archive.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    key = "training-examples/questions.tar"

    def download_file(bucket, object_key, filename, extra_args=None, **options):
        assert (bucket, object_key) == (BUCKET, key)
        assert extra_args is None
        assert options["Config"].max_concurrency == 4
        with open(filename, "wb") as output:
            output.write(raw)

    store = Sources(tmp_path / "objects", client=SimpleNamespace(download_file=download_file))
    ref = {"format": "verified-question-archive", "state": "published", "sha256": digest, "key": key}
    live = [{"question_refs": build_list.packed([ref])}]
    build_list.archives(store, live, workers=1)

    assert store.archives[key].is_file()
    offset, size = store.archive_index(digest)["questions.jsonl.gz"]
    with store.object_stream(key, offset, size) as read:
        assert read(size) == payload


def test_draws_box_and_rescales_location():
    original = Image.new("RGB", (900, 630), "black")
    ImageDraw.Draw(original).rectangle((170, 130, 490, 430), fill="white")
    record = {"source": "demo", "item_id": "demo:1", "media": [{"role": "input", "media_id": "m"}]}
    question = {
        "type": "box",
        "item_id": "demo:1",
        "input_media_id": "m",
        "region_display": "box",
        "source_box": [170, 130, 320, 300],
        "object_id": None,
        "question": "What is inside the box?",
        "answer": "white square",
    }
    first = render_example(None, record, "box", question, 9, original=original)
    second = render_example(None, record, "box", question, 9, original=original)
    assert first.image.size == fit(original).size
    assert first.payload == second.payload
    assert any(r != g or g != b for r, g, b in first.image.get_flattened_data())
    assert first.target == '{"answer": "white square"}'

    location = {**question, "type": "location", "region_display": None, "answer": [170, 130, 320, 300]}
    result = render_example(None, record, "location", location, 9, original=original)
    assert result.target == '{"answer": [97, 72, 182, 167]}'


def test_sealed_stage_serves_collator_input_without_s3(tmp_path, monkeypatch):
    clean = Image.new("RGB", (37, 29), "cyan")
    row = {"id": "sample:description", "picture_sha256": picture_sha256(clean)}
    document = {"sha256": "sealed-list", "examples": [row]}
    expected = render_example(None, {}, "description", {"description": "A cyan picture."}, seed=2, original=clean)
    conversation = json.dumps((expected.messages, expected.target), ensure_ascii=False).encode()
    path = tmp_path / "pictures.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(SCHEMA)
        db.executemany(
            "INSERT INTO metadata VALUES (?, ?)",
            {
                "format": STAGED_FORMAT,
                "list_sha256": document["sha256"],
                "size": "1",
                "epoch": "0",
                "complete": "1",
            }.items(),
        )
        db.execute(
            "INSERT INTO pictures VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("sample", row["picture_sha256"], *expected.source_size, expected.payload, sha256(expected.payload), b""),
        )
        db.execute(
            "INSERT INTO examples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                0,
                row["id"],
                "sample",
                None,
                sha256(expected.payload),
                conversation,
                sha256(conversation),
                None,
                None,
                None,
            ),
        )

    def unexpected_s3(*args, **kwargs):
        raise AssertionError("Staged examples must never open original S3 sources")

    monkeypatch.setattr(train, "Sources", unexpected_s3)
    loaded = train.open_examples(document, tmp_path / "cache", staged=path)
    actual = loaded.example(0)
    assert actual.payload == expected.payload
    assert actual.messages == expected.messages
    assert actual.target == expected.target
    assert actual.image.tobytes() == expected.image.tobytes()
    assert actual.source_size == expected.source_size
    with pytest.raises(ValueError, match="epoch zero"):
        loaded.set_epoch(1)
    with pytest.raises(ValueError, match="do not match the sealed training list"):
        train.open_examples({**document, "sha256": "wrong"}, tmp_path / "cache", staged=path)
