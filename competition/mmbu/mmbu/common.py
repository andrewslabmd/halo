import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FIELDS = ("modality", "submodality", "specimen", "body part", "stain", "medical domain")


def literal(value):
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
    return value


def annotated(row):
    return {
        field: literal(row["metadata_" + field.replace(" ", "_")])
        for field in FIELDS
        if row.get("metadata_" + field.replace(" ", "_")) not in (None, "", [], "[]")
    }


def rows(data_dir):
    return [json.loads(line) for line in (Path(data_dir) / "metadata.jsonl").read_text().splitlines()]


def prompt(name):
    return (ROOT / "prompts" / (name + ".txt")).read_text().rstrip("\n")


def task_group(row):
    task = row["task"]
    if task.startswith("object detection"):
        return "object detection"
    if "from segmentation" in task:
        return "fine-grained from segmentation"
    if "from detection" in task:
        return "fine-grained from detection"
    return "counting" if task.startswith("counting") else "classification"


def messages(row, pass_name, image):
    if pass_name == "task":
        group = task_group(row)
        suffix = (
            "detection"
            if group == "object detection"
            else ("multi-label" if group == "fine-grained from segmentation" else "single-answer")
        )
        return [
            {"role": "system", "content": [{"type": "text", "text": prompt("task-system")}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": row["question"] + "\n\n" + prompt(suffix)},
                ],
            },
        ]
    fields = ", ".join(annotated(row))
    text = prompt("context").replace("{fields}", fields)
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def parse_reply(text, pass_name):
    """Organizer clarifications (Oct 8/17): last extractable JSON, no raw fallback.

    Scan decoded JSON values rather than braces inside already decoded strings.
    A later object with the requested key supersedes earlier objects even if its
    value is unusable. Do not repair invalid JSON or infer an answer from prose.
    """
    if pass_name not in ('task', 'context'):
        raise ValueError('Unknown pass')
    text = re.sub(r'<think\b[^>]*>.*?</think\s*>', '', text, flags=re.S | re.I)
    decoder = json.JSONDecoder(parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    key = 'answer' if pass_name == 'task' else 'predicted_metadata'
    found = None
    position = 0
    while position < len(text):
        if text[position] != '{':
            position += 1
            continue
        try:
            obj, length = decoder.raw_decode(text, position)
        except ValueError:
            position += 1
            continue
        if isinstance(obj, dict) and key in obj:
            found = obj
        position = length
    if found is None:
        raise ValueError('No parseable JSON with ' + key)
    value = found[key]
    if pass_name == 'task':
        if value is None or isinstance(value, (dict, bool)):
            raise ValueError('Invalid answer value')
        return value
    if not isinstance(value, dict):
        raise ValueError('Invalid predicted_metadata object')
    # Accept the documented space/underscore field-name spellings. A collision
    # is ambiguous, so fail rather than silently discard one field value.
    result = {}
    for field, prediction in value.items():
        field = field.replace('_', ' ')
        if field in result:
            raise ValueError('Duplicate metadata field alias')
        result[field] = prediction
    return result
