"""Caption reconstruction with synthetic source tables and ordinary release digests."""

import json
from http import HTTPStatus
from io import BytesIO

import pytest

from competition.mmbu.scripts.release import passages
from competition.mmbu.scripts.release.records import packed, sha, write_gzip


def test_training_caption_selection_and_serialization():
    text = {"messages": [{"role": "user", "content": "Describe the figure."}]}
    caption = "Blue café sign."
    expected = sha(json.dumps([text["messages"], caption], ensure_ascii=False).encode())
    item = {
        "id": "fig",
        "dataset": "medicat",
        "kind": "description",
        "split": "train",
        "conversation_sha256": expected,
    }
    assert passages.restore(item, text, ["Short sign.", caption]) == caption
    with pytest.raises(ValueError, match="No exact passage"):
        passages.restore(item, text, ["Short sign."])

    wrapped = '{"answer": "Blue café sign."}'
    item.update(
        dataset="multicare",
        kind="whole",
        conversation_sha256=sha(json.dumps([text["messages"], wrapped], ensure_ascii=False).encode()),
    )
    assert passages.restore(item, text, [caption]) == wrapped
    text.update(answer_prefix="Image showing ")
    item.update(
        kind="description",
        conversation_sha256=sha(json.dumps([text["messages"], "Image showing a triangle."]).encode()),
    )
    assert (
        passages.restore(item, text, ["Photograph shows a   triangle. Note the shape."]) == "Image showing a triangle."
    )


def test_medicat_joins_on_pdf_and_figure(tmp_path):
    table = tmp_path / "figures.jsonl"
    records = [
        {"pdf_hash": "p", "fig_uri": "a.png", "s2_caption": "One", "s2orc_caption": "Two"},
        {"pdf_hash": "q", "fig_uri": "a.png", "s2_caption": "Three"},
    ]
    table.write_bytes(b"".join(packed(r) + b"\n" for r in records))
    wanted = "release/figures/p_a.png"
    assert passages.captions("medicat", table, {wanted}) == {wanted: {"One", "Two"}}
    with pytest.raises(ValueError, match="Missing publisher captions"):
        passages.captions("medicat", table, {wanted, "release/figures/q_b.png"})


def test_eval_recovery_and_integrity(tmp_path, monkeypatch):
    table = tmp_path / "captions.csv"
    table.write_bytes(b'file,caption\r\nphoto.webp,"A circle, drawn in blue."\r\n')
    monkeypatch.setitem(passages.TABLE_HASHES, "multicare", sha(table.read_bytes()))
    fields = {"id": "task", "dataset": "multicare", "item_id": "multicare:edition:photo.webp", "kind": "whole"}
    text = dict(
        **fields,
        native_id="photo.webp",
        position=0,
        answer=None,
        answer_status="source_only",
        text_provenance="source_caption",
        messages=["Caption?"],
    )
    raw = packed(text) + b"\n"
    image = {"picture_id": "picture", "image_sha256": "a" * 64, "source_size": [20, 20], "shown_size": [20, 20]}
    answer = "A circle, drawn in blue."
    example = dict(
        **fields,
        **image,
        task_kind="whole",
        image="images/" + "a" * 64 + ".jpg",
        messages=["Caption?"],
        answer=answer,
        question_id=sha(json.dumps(["multicare", 0, fields["item_id"], None, answer]).encode()),
    )
    item = dict(
        **fields,
        **image,
        native_id="photo.webp",
        answer_status="source_only",
        split="eval",
        text_sha256=sha(raw),
        example_sha256=sha(packed(example)),
    )
    conversations = tmp_path / "conversations.jsonl.gz"
    index = tmp_path / "index.jsonl.gz"
    write_gzip(conversations, [raw])
    write_gzip(index, [packed(item) + b"\n"])
    report = {
        "split": "eval",
        "rows": 1,
        "index_sha256": sha(index.read_bytes()),
        "conversations_sha256": sha(conversations.read_bytes()),
        "source_only_answers_by_dataset": {"multicare": 1},
    }
    (tmp_path / "coverage.json").write_bytes(packed(report))
    output = tmp_path / "restored.jsonl"
    assert passages.rebuild(tmp_path, output, multicare=table) == 1
    assert json.loads(output.read_bytes()) == {"id": "task", "answer": answer}
    assert output.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        passages.rebuild(tmp_path, output, multicare=table)
    failed = tmp_path / "failed.jsonl"
    table.write_bytes(b"file,caption\nphoto.webp,different\n")
    with pytest.raises(ValueError, match="Wrong publisher table"):
        passages.rebuild(tmp_path, failed, multicare=table)
    monkeypatch.setitem(passages.TABLE_HASHES, "multicare", sha(table.read_bytes()))
    with pytest.raises(ValueError, match="No exact passage"):
        passages.rebuild(tmp_path, failed, multicare=table)
    conversations.write_bytes(b"bad data")
    with pytest.raises(ValueError, match="Digest mismatch"):
        passages.rebuild(tmp_path, failed, multicare=table)
    assert not failed.exists()


def test_medicat_rejects_full_archive_response(tmp_path, monkeypatch):
    class FullArchive(BytesIO):
        status = HTTPStatus.OK

        def read(self, *args):
            pytest.fail("Unexpected full archive read")

    monkeypatch.setattr(passages, "urlopen", lambda *args, **kwargs: FullArchive())
    with pytest.raises(ValueError, match="archive range unavailable"):
        passages.download_medicat(tmp_path / "metadata")
