from fractions import Fraction

import av
import numpy as np
import tifffile
from av.video.reformatter import ColorRange, Colorspace
from PIL import Image
from pydicom import dcmread
from pydicom.pixels import apply_modality_lut, apply_voi_lut, pixel_array

from competition.mmbu.scripts.standardize.image_input import VIDEO, locate_image, open_input, read_nifti_slice

# swscale coefficients in R from Cr, B from Cb, G from Cb, G from Cr order.
_BT601 = (104597, 132201, -25675, -53279)
_YUV_MATRICES = {
    Colorspace.ITU709: (117489, 138438, -13975, -34925),
    Colorspace.FCC: (104448, 132798, -24759, -53109),
    Colorspace.SMPTE240M: (117579, 136230, -16907, -35559),
    Colorspace.BT2020: (110013, 140363, -12277, -42626),
    10: (110013, 140363, -12277, -42626),  # BT.2020 constant luminance
}
_CHROMA_ROWS = {"yuv420p": 2, "yuvj420p": 2, "yuva420p": 2, "yuv422p": 1, "yuvj422p": 1}


def rgb(pixels):
    pixels = np.asarray(pixels)
    if pixels.dtype == np.uint8:
        return Image.fromarray(pixels).convert("RGB")
    lo, hi = np.nanpercentile(pixels, [1, 99])
    scaled = np.clip((pixels - lo) / max(hi - lo, 1e-6), 0, 1)
    return Image.fromarray((scaled * 255).astype(np.uint8)).convert("RGB")


def render_tile(stream, level, x, y):
    with tifffile.TiffFile(stream) as slide:
        page = slide.series[0].levels[level].pages[0]
        across = -(-page.imagewidth // page.tilewidth)
        down = -(-page.imagelength // page.tilelength)
        if not (x < across and y < down):
            raise IndexError("Tile is outside the image")
        index = y * across + x
        stride = across * down
        channels = page.samplesperpixel if page.planarconfig == 2 else 1
        planes = []
        for segment in range(index, index + stride * channels, stride):
            stream.seek(page.dataoffsets[segment])
            pixels, _, _ = page.decode(stream.read(page.databytecounts[segment]), segment, jpegtables=page.jpegtables)
            planes.append(pixels[0])
        return rgb(np.concatenate(planes, axis=-1).squeeze())


def _video_rgb(frame):
    """Use the fixed-point swscale RGB rounding that sealed the reference views."""
    fmt = frame.format.name
    chroma_rows = _CHROMA_ROWS.get(fmt)
    if chroma_rows is None or frame.width % 16 or frame.height % 2:
        return frame.to_image().convert("RGB")

    y, cb, cr = (
        np.frombuffer(plane, dtype=np.uint8).reshape(plane.height, plane.line_size)[:, : plane.width].astype(np.int32)
        for plane in frame.planes[:3]
    )
    cb = cb.repeat(chroma_rows, axis=0).repeat(2, axis=1) - 128
    cr = cr.repeat(chroma_rows, axis=0).repeat(2, axis=1) - 128
    red, blue, green_cb, green_cr = _YUV_MATRICES.get(frame.colorspace, _BT601)
    if frame.color_range == ColorRange.JPEG or fmt.startswith("yuvj"):
        red, blue, green_cb, green_cr = (
            int(coefficient * 224 / 255) for coefficient in (red, blue, green_cb, green_cr)
        )
        luma = y * 2
    else:
        luma = ((y - 16) * 9539) >> 12  # swscale's 13-bit coefficient for 255 / 219

    # Round each 13-bit coefficient once. The original conversion truncates
    # each product before adding the channels and rounding to eight bits.
    r = luma + ((cr * ((red + 4) // 8)) >> 12)
    g = luma + ((cb * ((green_cb + 4) // 8)) >> 12) + ((cr * ((green_cr + 4) // 8)) >> 12)
    b = luma + ((cb * ((blue + 4) // 8)) >> 12)
    pixels = np.clip((np.stack((r, g, b), axis=-1) + 1) >> 1, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def render_video(stream, index, raw):
    clock = raw.get("presentation_time")
    clock = clock if isinstance(clock, dict) else {}
    ticks, timescale = clock.get("ticks"), clock.get("timescale")
    if type(ticks) is int and type(timescale) is int and timescale > 0:
        timestamp = Fraction(ticks, timescale)
    elif type(raw.get("presentation_timestamp_ticks")) is int and raw.get("native_time_base"):
        timestamp = raw["presentation_timestamp_ticks"] * Fraction(raw["native_time_base"])
    else:
        timestamp = None
    if timestamp is not None:
        with av.open(stream) as video:
            track = video.streams.video[0]
            position = timestamp / track.time_base
            if position.denominator == 1:
                video.seek(int(position), stream=track, backward=True)
                for frame in video.decode(track):
                    if frame.pts is None:
                        continue
                    actual = frame.pts * frame.time_base
                    if actual == timestamp:
                        return _video_rgb(frame)
                    if actual > timestamp:
                        break
        stream.seek(0)
    with av.open(stream) as video:
        for position, frame in enumerate(video.decode(video=0)):
            if position == index:
                if timestamp is not None and (frame.pts is None or frame.pts * frame.time_base != timestamp):
                    raise ValueError("Video frame index and presentation timestamp disagree")
                return _video_rgb(frame)
    raise IndexError("Video frame index is outside the stream")


def render(s3, record, *, open_picture=open_input):
    picture = locate_image(record)
    selector = picture.selector
    with open_picture(s3, picture) as stream:
        if selector and selector[0] == "tile":
            return render_tile(stream, *selector[1:])
        if selector and selector[0] == "slice_index" and picture.name.endswith((".nii", ".nii.gz")):
            return rgb(read_nifti_slice(stream, picture.name, *selector[1:]))
        if picture.format == VIDEO:
            return render_video(stream, selector[1], record.get("raw") or {})
        if picture.name.endswith((".dcm", ".dicom", ".ima")) or picture.media.get("kind") == "dicom":
            metadata = dcmread(stream, force=True, stop_before_pixels=True)
            stream.seek(0)
            pixels = pixel_array(stream, index=selector[1] if selector else 0)
            if metadata.SamplesPerPixel == 1:
                pixels = apply_voi_lut(apply_modality_lut(pixels, metadata), metadata)
                if metadata.PhotometricInterpretation == "MONOCHROME1":
                    pixels = -pixels.astype(float)
            return rgb(pixels)
        with Image.open(stream) as image:
            if selector:
                image.seek(selector[1])
            if image.mode in {"I", "F"} or image.mode.startswith("I;16"):
                return rgb(np.asarray(image, dtype=np.float32))
            return image.convert("RGB")
