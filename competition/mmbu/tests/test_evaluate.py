import io

from PIL import Image

from competition.mmbu.eval_data import export_overlay, render_task
from competition.mmbu.mmbu.common import prompt
from competition.mmbu.mmbu.score import best_iou
from competition.mmbu.scripts.overlays.draw_overlays import draw_question_input
from competition.mmbu.scripts.testset.score import count_value


def test_out_of_range_numeric_replies_fail_the_fixed_rules():
    assert count_value("9" * 4_400) is None
    assert best_iou([[10**400, 0, 5, 5], [0, 0, 5, 5]], [0, 0, 5, 5]) == 1
    assert best_iou([0, 0, 1e-250, 1e-250], [0, 0, 1e-250, 1e-250]) == 0


def test_overlay_export_redraws_the_original_cue():
    original = Image.new("RGB", (320, 240), (101, 118, 123))
    shown = original.resize((160, 120))
    record = {"item_id": "picture", "media": [{"role": "input", "media_id": "input"}]}
    question = {
        "id": "question",
        "item_id": "picture",
        "input_media_id": "input",
        "region_display": "box",
        "type": "box",
        "question": "What does the box indicate?",
        "source_box": [42, 58, 112, 80],
    }
    seed = 20261210
    marked, text = draw_question_input(None, record, question, original, seed=seed, shown=shown)
    assert marked.tobytes() != shown.tobytes()
    row = {
        "id": "task",
        "item_id": "picture",
        "question_id": "question",
        "shown_size": [160, 120],
        "kind": "box",
        "messages": [{"content": [{"type": "text", "text": text + "\n\n" + prompt("single-answer")}]}],
    }
    data = export_overlay(None, record, question, original, shown)
    output = io.BytesIO()
    marked.save(output, format="JPEG", quality=95, subsampling=0)
    output.seek(0)
    with Image.open(output) as golden:
        assert render_task(row, data, seed).tobytes() == golden.tobytes()
