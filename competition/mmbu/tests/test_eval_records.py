import base64
import gzip
import io
import json

import pytest
from PIL import Image

from competition.mmbu import evaluate
from competition.mmbu.compare import OPEN, select_ids
from competition.mmbu.eval_records import file_hash, input_hash, read_records
from competition.mmbu.frontier import Spend, parse_response, payload


def miniature():
    rows, pictures = [], []
    for index in range(20):
        kind = ("box", "count", "whole", "outline", "location")[index % 5]
        pictures.append({"picture_id": index, "display": "box" if kind == "box" else None})
        rows.extend(
            [
                {
                    "id": f"t{index}",
                    "picture_id": index,
                    "kind": kind,
                    "question": f"Question {index}?",
                    "answer": "lung",
                },
                {"id": f"c{index}", "picture_id": index, "kind": "context", "answer": {"specimen": "human"}},
            ]
        )
    return {"rows": rows, "pictures": pictures}


def test_three_pairs_and_prediction_integrity(tmp_path, monkeypatch):
    release = miniature()
    release["rows"] = release["rows"][:2]
    release["pictures"] = release["pictures"][:1]
    manifest = tmp_path / "manifest"
    manifest.write_text("fixture")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    launches = []

    def generate(output, model_id, revision, seed, keys, *, release=None, assets=None, prompts=None):
        assert prompts is None
        assert release
        launches.append((model_id, seed))
        replies = ['{"answer":"pulmonary organ"}', '{"predicted_metadata":{"specimen":"human"}}']
        output.write_text("".join(json.dumps({"id": k, "raw": v}) + "\n" for k, v in zip(keys, replies, strict=True)))

    monkeypatch.setattr(evaluate, "run_stage", generate)
    out = tmp_path / "results"
    report = evaluate.run_pairs(out, manifest, release, tmp_path, str(adapter))
    assert launches == [(m, s) for s in (1210, 1211, 1212) for m in (evaluate.BASE, str(adapter.resolve()))]
    for side, runs in report["predictions"].items():
        for row in runs:
            path = out / str(row["seed"]) / side
            assert file_hash(path / "predictions.jsonl") == row["predictions_sha256"]
            assert file_hash(manifest) == row["manifest_sha256"]
    with pytest.raises(FileExistsError):
        evaluate.run_pairs(out, manifest, release, tmp_path, str(adapter))


@pytest.mark.parametrize("keys", [["a", "a"], ["a"], ["a", "b", "c"]])
def test_missing_unexpected_and_repeated_keys(tmp_path, keys):
    output = tmp_path / "predictions.jsonl"
    output.write_text("".join(json.dumps({"id": k, "raw": "x"}) + "\n" for k in keys))
    with pytest.raises(ValueError):
        read_records(output, ["a", "b"])


def test_nested_reference_pilots():
    release = miniature()
    assert len(OPEN) == 4 and all(len(r) == 40 for _, r in OPEN.values())
    assert select_ids(release, "marked") == ["t0", "c0"]
    assert len(select_ids(release, "pilot")) == 40
    assert set(select_ids(release, "pilot")) <= set(select_ids(release, "full"))


@pytest.mark.parametrize("name", ["opus", "astra"])
def test_api_uses_frozen_image_and_words(name):
    source = Image.new("RGB", (23, 12), (12, 45, 78))
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "system"}]},
        {"role": "user", "content": [{"type": "image", "image": "secret-id"}, {"type": "text", "text": "user"}]},
    ]
    data, settings = payload(name, "model", messages, source)
    if name == "opus":
        assert data["system"] == messages[0]["content"]
        first, second = data["messages"][0]["content"]
        png = first["source"]["data"]
        assert settings["max_tokens"] == 2048 and settings["output_config"]["effort"] == "low"
    else:
        assert data["input"][0]["content"][0]["text"] == "system"
        first, second = data["input"][1]["content"]
        png = first["image_url"].split(",")[1]
        assert settings["max_output_tokens"] == 2048 and settings["reasoning"]["effort"] == "low"
    assert second["text"] == "user" and "secret-id" not in json.dumps(data)
    with Image.open(io.BytesIO(base64.b64decode(png))) as restored:
        assert source.tobytes() == restored.tobytes()


def test_response_limits_and_unknown_charges(tmp_path):
    common = {"model": "name", "id": "id", "usage": {"input_tokens": 15, "output_tokens": 20}}
    reply = parse_response(
        "astra", common | {"status": "incomplete", "output": [], "incomplete_details": {"reason": "max_output_tokens"}}
    )
    assert reply["truncated"] and reply["raw"] == ""
    assert parse_response("opus", common | {"content": [], "stop_reason": "refusal"})["refusal"]
    ledger = Spend(tmp_path, 1)
    attempt = ledger.charge("x", 800000)
    with pytest.raises(RuntimeError, match="budget"):
        Spend(tmp_path, 1).charge("y", 300000)
    ledger.charge("x", 50000, attempt)
    assert Spend(tmp_path, 1).charge("y", 300000)


def test_reconstructed_manifest_preserves_every_scored_input(tmp_path):
    manifest = tmp_path / "manifest.gz"
    release = {
        "seed": 123,
        "rows": [{"id": "t", "answer": "abc", "messages": [{"text": "what?"}]}],
        "pictures": [{"picture_id": "p", "item_id": "i", "dataset": "d", "display": "box"}],
    }

    def fingerprint():
        manifest.write_bytes(gzip.compress(json.dumps(release).encode()))
        return input_hash(manifest)

    reference = fingerprint()
    release["pictures"][0]["source_media"] = "private"
    release["rows"][0]["status"] = "sealed"
    assert fingerprint() == reference
    for target, key, change in (
        (release, "seed", 456),
        (release["pictures"][0], "display", None),
        (release["rows"][0], "answer", "xyz"),
        (release["rows"][0], "messages", []),
    ):
        current = target[key]
        target[key] = change
        assert fingerprint() != reference
        target[key] = current
