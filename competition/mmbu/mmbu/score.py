"""MMBU fixed box and judge-output rules from mmbu/score.py."""

import math
import re

from .common import literal, prompt


def boxes(value):
    value = literal(value)
    if not isinstance(value, (tuple, list)) or not value:
        return []
    if len(value) == 4 and all(isinstance(x, (float, int)) and not isinstance(x, bool) for x in value):
        try:
            coords = tuple(map(float, value))
        except OverflowError:
            return []
        return [coords] if all(map(math.isfinite, coords)) and min(coords[2:]) > 0 else []
    return [box for entry in value for box in boxes(entry)]


def iou(a, b):
    x = max(0, min(a[0]+a[2], b[0]+b[2])-max(a[0], b[0]))
    y = max(0, min(a[1]+a[3], b[1]+b[3])-max(a[1], b[1]))
    intersection = x*y
    union = a[2]*a[3]+b[2]*b[3]-intersection
    return intersection / union if union > 0 and math.isfinite(union) else 0.0


def best_iou(prediction, reference):
    return max((iou(a, b) for a in boxes(prediction) for b in boxes(reference)), default=0.0)


def task_judge_prompt(row, answer):
    options = literal(row['options'])
    labels = '\n'.join('- ' + re.sub(r'^\s*[A-Za-z][).]\s*', '', str(x)) for x in options)
    return prompt('task-judge').format(label_set=labels, question=row['question'],
                                      true_answer=row['answer'], model_answer=answer)


def parse_judge_verdict(raw):
    """Read an explicit terminal verdict, never infer one from the rationale."""
    markers = re.findall(r'\[RESULT\]\s*([01])(?!\d)|\[([01])\]', raw)
    verdicts = {a or b for a, b in markers}
    match = re.search(r'(?:\[RESULT\]\s*([01])|\[([01])\])\s*$', raw)
    if match and len(verdicts) == 1:
        return int(match[1] or match[2])
    return None
