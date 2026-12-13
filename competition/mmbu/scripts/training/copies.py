import io

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import uniform_filter

COPY_REASON = "copy of an MMBU dev-set image (self-evaluation)"

RULES = [
    {"ssim": 0.95, "correlation": 0.97, "mae": 8, "texture": 2},
    {"ssim": 0.90, "correlation": 0.98, "mae": 8, "texture": 5},
    {"ssim": 0.94, "correlation": 0.965, "mae": 3, "texture": 5},
    {"ssim": 0.98, "correlation": 0.95, "mae": 1, "texture": 1},
    {"ssim": 0.90, "correlation": 0.965, "detail_correlation": 0.88, "mae": 12, "texture": 1},
    {"ssim": 0.85, "correlation": 0.98, "detail_correlation": 0.94, "aligned_mae": 12, "mae": 25, "texture": 5},
]


def gray_frames(source):
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    with Image.open(source) as image:
        frames = []
        for n in range(getattr(image, "n_frames", 1)):
            try:
                frame = _frame(image, n)
            except SyntaxError:
                # Same rule as mmbu.collect.fingerprints: a broken MPO secondary
                # frame is skipped (it is recorded in the source fingerprints);
                # frame 0 and every other format still fail loudly.
                if image.format != "MPO" or n == 0:
                    raise
                continue
            frames.append(ImageOps.exif_transpose(frame).convert("L"))
        return frames


def _frame(image, n):
    image.seek(n)
    return image.copy()


def variants(image):
    yield image
    w, h = image.size
    if w != h:
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        yield image.crop((left, top, left + side, top + side))


def metrics(a, b, cap=64):
    n = min(cap, *a.size, *b.size)
    if n < 8:
        return {"ssim": 0.0, "correlation": 0.0, "mae": 255.0, "texture": 0.0}
    x, y = [np.asarray(im.resize((n, n), Image.Resampling.LANCZOS), dtype=np.float64) for im in (a, b)]
    sx, sy = x.std(), y.std()
    correlation = float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)) if min(sx, sy) else 0.0
    ux, uy = uniform_filter(x, 7), uniform_filter(y, 7)
    vx, vy = uniform_filter(x * x, 7) - ux * ux, uniform_filter(y * y, 7) - uy * uy
    cov = uniform_filter(x * y, 7) - ux * uy
    c1, c2 = 6.5025, 58.5225
    score = ((2 * ux * uy + c1) * (2 * cov + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    aligned_mae = float(np.abs((x - x.mean()) * (sy / sx) + y.mean() - y).mean()) if sx else 255.0
    dx, dy = x - ux, y - uy
    detail = (
        float(np.mean((dx - dx.mean()) * (dy - dy.mean())) / (dx.std() * dy.std())) if min(dx.std(), dy.std()) else 0.0
    )
    return {
        "ssim": float(score[3:-3, 3:-3].mean()),
        "correlation": correlation,
        "detail_correlation": detail,
        "aligned_mae": aligned_mae,
        "mae": float(np.abs(x - y).mean()),
        "texture": float(min(sx, sy)),
    }


def confirmed(m):
    return any(
        m["ssim"] >= rule["ssim"]
        and m["correlation"] >= rule["correlation"]
        and m["mae"] <= rule["mae"]
        and m["texture"] >= rule["texture"]
        and m.get("detail_correlation", 0) >= rule.get("detail_correlation", 0)
        and m.get("aligned_mae", 255) <= rule.get("aligned_mae", 255)
        for rule in RULES
    )


def compare_frames(a, b):
    scores = [
        dict(metrics(x, y, cap), train_crop=i, dev_crop=j, cap=cap)
        for i, x in enumerate(variants(a))
        for j, y in enumerate(variants(b))
        for cap in (32, 64)
    ]
    return max(scores, key=lambda m: (confirmed(m), m["ssim"]))


def is_copy(a, b):
    return any(confirmed(compare_frames(x, y)) for x in gray_frames(a) for y in gray_frames(b))
