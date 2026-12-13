import json

from competition.mmbu.mmbu.common import FIELDS

CONTEXT_FIELDS = tuple((field, field.replace(" ", "_")) for field in FIELDS)


def targets(record, *, provenance=False):
    """Use the answer text stored in the record for every present field."""
    values = record.get("image_context") or {}
    answers = {field: values[key] for field, key in CONTEXT_FIELDS if isinstance(values.get(key), str) and values[key]}
    source = None
    if provenance:
        source = {
            "stored_image_context_json": json.dumps(values, ensure_ascii=False),
            "image_context_provenance_json": json.dumps(
                record.get("image_context_provenance") or {}, ensure_ascii=False
            ),
        }
    return answers, source
