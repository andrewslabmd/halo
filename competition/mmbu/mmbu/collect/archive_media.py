import io
import lzma
import struct
import zipfile
import zlib

ZIP_DEFLATE64 = 9


def inflate64_chunks(stream):
    from inflate64 import Inflater  # noqa: PLC0415 (only needed for Deflate64 archives)

    inflater = Inflater()
    # inflate64 1.0.4 keeps a reference to each input exporter. Feed it the
    # same bounded buffer for the entire member to avoid retaining each chunk.
    buffer = memoryview(bytearray(64 * 1024))
    while length := stream.readinto(buffer):
        while length < len(buffer):
            part = stream.readinto(buffer[length:])
            if not part:
                break
            length += part
        if inflater.eof:
            raise ValueError("Unexpected bytes after Deflate64 member")
        yield inflater.inflate(buffer if length == len(buffer) else buffer[:length])
    if not inflater.eof:
        raise ValueError("Incomplete Deflate64 member")


def decode_zip_member(payload, locator, expected_size):
    compression = locator["zip_compression"]
    if compression == zipfile.ZIP_DEFLATED:
        decoder = zlib.decompressobj(-zlib.MAX_WBITS)
        data = decoder.decompress(payload, expected_size + 1)
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Invalid ZIP member stream")
    elif compression == zipfile.ZIP_STORED:
        data = payload
    elif compression == ZIP_DEFLATE64:
        data = b"".join(inflate64_chunks(io.BytesIO(payload)))
    elif compression == zipfile.ZIP_LZMA:
        if len(payload) < 9 or struct.unpack_from("<H", payload, 2)[0] != 5:
            raise ValueError("Invalid ZIP LZMA properties")
        pb, remaining = divmod(payload[4], 45)
        lp, lc = divmod(remaining, 9)
        dictionary_size = struct.unpack_from("<I", payload, 5)[0]
        decoder = lzma.LZMADecompressor(
            lzma.FORMAT_RAW,
            filters=[
                {"id": lzma.FILTER_LZMA1, "dict_size": dictionary_size, "pb": pb, "lp": lp, "lc": lc},
            ],
        )
        data = decoder.decompress(payload[9:], max_length=expected_size + 1)
        if decoder.unused_data or (locator["zip_lzma_end_marker"] and not decoder.eof):
            raise ValueError("Invalid ZIP LZMA member stream")
    else:
        raise ValueError(f"Unsupported ZIP media compression: {compression}")
    if len(data) != expected_size:
        raise ValueError("ZIP media size differs")
    return data


def zip_read_args(media):
    locator = media["provenance"]
    offset, length = locator["zip_data_offset"], locator["zip_compressed_length"]
    if offset < 0 or length <= 0:
        raise ValueError("Invalid ZIP byte range")
    return f"bytes={offset}-{offset + length - 1}"


def dicom_jpeg(payload):
    """Return a single native JPEG frame without transcoding its pixels."""
    from pydicom import dcmread  # noqa: PLC0415 - only source DICOMs need pydicom
    from pydicom.encaps import generate_frames  # noqa: PLC0415
    from pydicom.uid import JPEGBaseline8Bit  # noqa: PLC0415

    item = dcmread(io.BytesIO(payload))
    if item.file_meta.TransferSyntaxUID != JPEGBaseline8Bit or int(item.get("NumberOfFrames", 1)) != 1:
        raise ValueError("Expected a single JPEG Baseline DICOM image")
    (frame,) = generate_frames(item.PixelData, number_of_frames=1)
    return item, frame


def decode_zip_media(payload, media):
    locator = media["provenance"]
    original_size = locator["zip_member_size"] if "zip_member_size" in locator else media["fingerprints"]["size_bytes"]
    data = decode_zip_member(payload, locator, original_size)
    if locator.get("native_media_encoding") == "single-frame-dicom-jpeg-baseline":
        _, data = dicom_jpeg(data)
    return data
