import gzip
import json

import pytest

from competition.mmbu.mmbu.figure_cues import MARKED, drawing_identity, figure_text, store_figure_cues
from competition.mmbu.scripts.training.sources import WORDING, Sources, sha256


def test_release_round_trip(tmp_path):
    q = {"dataset": "demo", "type": "whole", "question": "What does the red line indicate?"}
    original = q["question"]
    store_figure_cues(q)
    assert "red" not in q["question"]
    site = ["shard", "s3://source/view", "hash"]
    payload = gzip.compress(json.dumps([q, site]).encode())
    obj = {"key": "new", "sha256": sha256(payload), "records": 1, "locator": site}
    manifest = {"format": WORDING, "dataset": "demo", "objects": [obj], "counts": {"whole": 1}}
    store = Sources(tmp_path, client=object())
    store.manifest = lambda ref: manifest
    (tmp_path / obj["sha256"]).write_bytes(payload)
    ref = {"format": WORDING, "records": 1}
    [(source, question, locator)] = store.questions("demo", ref, [])
    assert source["key"] == "new" and source["line"] == 0
    assert locator == site and figure_text(question) == original
    with pytest.raises(ValueError, match="manifest"):
        list(store.questions("demo", dict(ref, records=2), []))


@pytest.mark.parametrize("kind", ["box", "outline"])
def test_long_prompt_preserves_draw_seed(kind):
    source = {"id": "same", "type": kind, "question": "What structure is shown?"}
    prefix, suffix = MARKED[kind]
    expanded = dict(source, question=prefix + source["question"] + suffix)
    assert drawing_identity(expanded) == drawing_identity(source) == source
    assert expanded["question"] != source["question"]
