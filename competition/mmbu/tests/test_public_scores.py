import csv
import gzip
import json
from pathlib import Path

import pytest

from competition.evidence import grade, verify
from competition.mmbu.scripts.training import sources


def test_archived_mode_does_not_initiate_an_aws_client(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "BUCKET", "")
    monkeypatch.setattr(sources, "s3_client", lambda: pytest.fail("Tried to use a live source"))
    with pytest.raises(ValueError, match="configured bucket"):
        sources.Sources(tmp_path)


def test_equal_question_credit():
    run = {
        "a": {"picture": "p", "kind": "whole", "grade": "1"},
        "b": {"picture": "q", "kind": "box", "grade": "0"},
        "c": {"picture": "p", "kind": "context", "fields": "specimen", "grade": "1"},
        "d": {"picture": "q", "kind": "context", "fields": "specimen|body part|stain|modality", "grade": "1000"},
    }
    result = verify.measure(run, "base-1210")
    assert result["context"] == 62.5
    assert result["score"] == 56.25
    assert result["by_kind"]["context"]["n"] == 2


def test_all_passes_match_manifest():
    folder = Path(verify.__file__).parent
    report = verify.verify(folder)
    assert report["replies"] == 19500
    assert set(report["runs"]) == set(verify.HALO)
    assert len(report["runs"]) == 13
    assert report["means"]["base"]["correct"] == 112
    assert report["means"]["tuned"]["correct"] == 356
    assert report["gain"] == pytest.approx(45.15)


@pytest.mark.parametrize("change", ["missing", "duplicate", "invalid"])
def test_bad_records_are_rejected(tmp_path, change):
    with gzip.open(Path(verify.__file__).with_name("decisions.csv.gz"), "rt") as f:
        reader = csv.DictReader(f)
        row = next(reader)
    if change == "invalid":
        row["grade"] = "2"
    with gzip.open(tmp_path / "decisions.csv.gz", "wt") as f:
        writer = csv.DictWriter(f, fieldnames=verify.COLUMNS)
        writer.writeheader()
        writer.writerow(row)
        if change == "duplicate":
            writer.writerow(row)
    with pytest.raises(
        ValueError,
        match={"duplicate": "Duplicate question", "missing": "Unexpected model passes", "invalid": "Invalid grades"}[
            change
        ],
    ):
        verify.read_decisions(tmp_path)


def test_grade_blind_text_and_overlap():
    jobs = {}
    r = grade.grade_input(jobs, "base-1210", "q", "p", "box", '{"answer":"lung"}', "lung", "What is marked?")
    assert len(jobs) == 1 and "base-1210" not in next(iter(jobs.values()))
    c = grade.grade_input(
        jobs, "base-1210", "c", "p", "context", '{"predicted_metadata":{"specimen":"human"}}', {"specimen": "human"}
    )
    assert len(jobs) == 2 and c["mode"] == "json"
    b = grade.grade_input(jobs, "base-1210", "b", "x", "location", '{"answer":[0,0,10,20]}', [0, 0, 20, 20])
    grade.apply({"base-1210": {"q": r, "c": c, "b": b}}, {k: 1 for k in jobs})
    assert r["grade"] == c["grade"] == b["grade"] == "1"
    assert float(b["iou"]) == 0.5


def test_conflicting_or_truncated_votes_cannot_score(tmp_path):
    assert grade.parse_vote("RESULT 1") == (1, True)
    assert grade.parse_vote("RESULT 1\nRESULT 0")[0] is None
    path = tmp_path / "votes.jsonl"
    path.write_text(json.dumps({"id": "q", "raw": "[RESULT] 1", "truncated": True}) + "\n")
    assert grade.parse_outputs([path], {"q": "text"}) == {}


def test_field_order_survives_json_reconstruction():
    fields = {"modality": "CT", "specimen": "human", "body part": "chest"}

    def build(reference):
        return grade.grade_input({}, "base-1210", "q", "p", "context", "{}", reference)

    original = build(fields)
    assert original["fields"] == "modality|specimen|body part"
    assert original == build(json.loads(json.dumps(fields, sort_keys=True)))
    assert original["prompts"] != build(fields | {"modality": "MRI"})["prompts"]
    with pytest.raises(ValueError, match="Unknown"):
        build(fields | {"typo": "other"})
