"""Exercise the submitted commands without downloading models or allocating GPUs."""

import gzip
import json
import shlex
from pathlib import Path
from string import Template

import pytest
import yaml

from competition.evidence import grade
from competition.mmbu import evaluate
from competition.mmbu.mmbu.common import prompt

COMPETITION = Path(__file__).resolve().parents[2]
SUBMISSION = yaml.safe_load((COMPETITION / "submission.yaml").read_text())


def test_training_command_uses_recorded_recipe():
    run, training = SUBMISSION["run"], SUBMISSION["finetune"]
    assert run["command"] == training["command"]
    tokens = shlex.split(run["command"])
    assert "torchrun" in tokens and f"--nproc_per_node={run['gpus']}" in tokens
    assert tokens[tokens.index("--module") + 1] == "competition.mmbu.scripts.training.train"
    assert tokens[tokens.index("--config") + 1] == run["config"] == training["recipe"]
    recipe = yaml.safe_load((COMPETITION.parent / run["config"]).read_text())
    assert recipe["seed"] == SUBMISSION["result"]["seed"]
    assert recipe["model_name_or_path"] == evaluate.BASE
    assert recipe["model_revision"] == evaluate.BASE_REVISION
    assert recipe["report_to"] == "none"
    for command in (run["command"], training["eval_command"]):
        assert command in (COMPETITION / "SUBMISSION.md").read_text()
        assert command in (COMPETITION / "mmbu/TRAINING.md").read_text()


def evaluation_input(root):
    # Real pair and field counts exercise the release reader and score denominator.
    pictures, rows = [], []
    suffix = prompt("single-answer")
    for i in range(750):
        picture = {"picture_id": i, "item_id": str(i), "dataset": "test", "display": None}
        pictures.append(picture)
        image = f"images/{i}.jpg"
        message = [{"type": "image", "image": image}, {"type": "text", "text": f"What is marked?\n\n{suffix}"}]
        for kind, answer in (("whole", "sample"), ("context", {"modality": "test"})):
            rows.append(
                picture
                | {
                    "id": f"{kind}-{i}",
                    "kind": kind,
                    "image": image,
                    "image_sha256": str(i),
                    "answer": answer,
                    "messages": [{"role": "user", "content": message}],
                }
            )
    with gzip.open(root / "eval-1500.json.gz", "wt") as stream:
        json.dump({"pictures": pictures, "rows": rows}, stream)


@pytest.mark.parametrize(("model", "seed"), [(evaluate.BASE, 0), (SUBMISSION["finetune"]["checkpoint"], 4294967295)])
def test_one_model_and_one_seed_per_call(tmp_path, monkeypatch, capsys, model, seed):
    evaluation_input(tmp_path)
    output = tmp_path / "output with spaces"
    calls = []

    def predict(path, model_id, revision, run_seed, keys, **kwargs):
        calls.append((model_id, revision, run_seed))
        with path.open("x") as stream:
            for key in keys:
                stream.write(json.dumps({"id": key, "raw": "sample"}) + "\n")

    def judge(jobs, destination):
        assert len(jobs) == 2
        with destination.open("x") as stream:
            for key, text in jobs.items():
                bit = int("What is marked?" in text)
                stream.write(json.dumps({"id": key, "raw": f"[RESULT] {bit}", "truncated": False}) + "\n")

    monkeypatch.setattr(evaluate, "run_stage", predict)
    monkeypatch.setattr(grade, "infer", judge)
    command = Template(SUBMISSION["finetune"]["eval_command"]).substitute(
        MODEL=model, SEED=seed, OUTPUT=output, EVAL_DATA=tmp_path
    )
    tokens = shlex.split(command)
    assert tokens[:3] == ["python", "-m", "competition.mmbu.evaluate"]
    evaluate.main(tokens[3:])
    result = json.loads(capsys.readouterr().out)
    assert calls == [(model, evaluate.BASE_REVISION if model == evaluate.BASE else None, seed)]
    assert result == json.loads((output / "score.json").read_text())
    assert result["model"] == model and result["seed"] == seed
    assert result["task"] == 100 and result["context"] == 0 and result["score"] == 50


def test_incomplete_judgments_do_not_produce_scores():
    with pytest.raises(ValueError, match="unresolved"):
        grade.score_runs({}, {"missing": "prompt"}, {})
