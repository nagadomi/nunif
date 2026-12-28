from waifu2x.ui_utils import needs_denoise


def _box(box_type, data):
    return (len(data) + 8).to_bytes(4, "big") + box_type + data


def test_needs_denoise(tmp_path):
    cases = {
        "a.jpg": (b"\xff\xd8\xff\xe0" + b"\x00" * 32, True),
        "a.png": (b"\x89PNG\r\n\x1a\n" + b"\x00" * 32, False),
        "lossless.webp": (b"RIFF\x20\x00\x00\x00WEBPVP8L" + b"\x00" * 32, False),
        "lossy.webp": (b"RIFF\x20\x00\x00\x00WEBPVP8 " + b"\x00" * 32, True),
        "plain.jxl": (
            _box(b"JXL ", b"\r\n\x87\n") + _box(b"ftyp", b"jxl \x00\x00\x00\x00") + _box(b"jxlc", b"\xff\x0a"),
            False,
        ),
        "jpeg.jxl": (
            _box(b"JXL ", b"\r\n\x87\n") + _box(b"ftyp", b"jxl \x00\x00\x00\x00") + _box(b"jbrd", b"xxxx"),
            True,
        ),
        "brob.jxl": (
            _box(b"JXL ", b"\r\n\x87\n") + _box(b"ftyp", b"jxl \x00\x00\x00\x00") + _box(b"brob", b"jbrdxxxx"),
            True,
        ),
    }
    for name, (data, expected) in cases.items():
        path = tmp_path / name
        path.write_bytes(data)
        assert needs_denoise(str(path)) is expected, name
    assert needs_denoise(str(tmp_path / "missing.jpg")) is False
