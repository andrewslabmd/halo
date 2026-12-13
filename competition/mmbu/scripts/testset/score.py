import re
import unicodedata

from competition.mmbu.mmbu.common import literal

KIND_OF_TASK = {
    "classification": "whole",
    "fine-grained from segmentation": "outline",
    "fine-grained from detection": "box",
    "object detection": "location",
    "counting": "count",
}

DEV_NAMES = {
    "x ray": "x-ray imaging",
    "mri": "magnetic resonance imaging",
    "ct": "computed tomography",
    "ultrasound": "ultrasound imaging",
}


def normalize(value):
    """Keep word boundaries: punctuation never concatenates separate words."""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    words = re.findall(r"[^\W_]+", text)
    return " ".join(
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "is", "us", "ies")) else w for w in words
    )


def concepts(value):
    value = literal(value)
    if not isinstance(value, (tuple, list)):
        value = str(value).split("|")
    return sorted({normalize(v) for v in value})


def modality_key(value):
    return "|".join(sorted(concepts([DEV_NAMES.get(normalize(v), v) for v in str(value).split("|")])))


def count_value(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        try:
            return int(value)
        except ValueError:
            return None
    return None
