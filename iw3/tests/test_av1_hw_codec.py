import argparse

import pytest

from iw3 import utils as U


def _args(*options: str) -> argparse.Namespace:
    return U.create_parser(required_true=False).parse_args(["--gpu", "0", *options])


def _set_available(monkeypatch: pytest.MonkeyPatch, *codecs: str) -> None:
    monkeypatch.setattr(U.VU, "has_video_codec", lambda codec, gpu_id=None: codec in codecs)


def test_unavailable_codec_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_available(monkeypatch, "av1_amf")
    assert U.get_available_av1_hw_codecs() == ["av1_amf"]
    with pytest.raises(ValueError, match="available AV1 hardware encoders: av1_amf"):
        U.validate_av1_hw_codec(_args("--video-codec", "av1_nvenc"))
    U.validate_av1_hw_codec(_args("--video-codec", "av1_amf"))
    U.validate_av1_hw_codec(_args("--video-codec", "libx264"))


def test_unsupported_pix_fmt_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_available(monkeypatch, "av1_nvenc")
    U.validate_av1_hw_codec(_args("--video-codec", "av1_nvenc", "--pix-fmt", "yuv420p10le"))
    with pytest.raises(ValueError, match="only supports --pix-fmt"):
        U.validate_av1_hw_codec(_args("--video-codec", "av1_nvenc", "--pix-fmt", "yuv444p"))


# nvenc codecs use qp instead of crf, but crf is accepted and passed as qp if qp isn't set for backward compatibility
@pytest.mark.parametrize("codec", ["h264_nvenc", "hevc_nvenc", "av1_nvenc"])
def test_nvenc_qp_falls_back_to_crf(codec: str) -> None:
    options = U.make_video_codec_option(_args("--video-codec", codec, "--crf", "10"))
    assert options["qp"] == "10"
    options = U.make_video_codec_option(_args("--video-codec", codec, "--crf", "10", "--qp", "0"))
    assert options["qp"] == "0"


# Other codecs get the level multiplied by 10 (e.g. 51 for 5.1).
# For NVENC, the number is different for each codec, so the level is passed by name.
# https://github.com/FFmpeg/FFmpeg/blob/n9.0.2/libavcodec/nvenc_hevc.c#L70
@pytest.mark.parametrize("codec", ["h264_nvenc", "hevc_nvenc", "av1_nvenc"])
def test_nvenc_level_is_passed_by_name(codec: str) -> None:
    options = U.make_video_codec_option(_args("--video-codec", codec, "--profile-level", "5.1"))
    assert options["level"] == "5.1"


def test_av1_nvenc_options() -> None:
    options = U.make_video_codec_option(
        _args("--video-codec", "av1_nvenc", "--qp", "100", "--profile-level", "5.1", "--preset", "p5")
    )
    assert options["rc"] == "constqp"
    assert options["qp"] == "100"
    assert options["level"] == "5.1"
    assert options["preset"] == "p5"
