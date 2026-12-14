import argparse

import pytest

from iw3 import utils as U


def _args(*options: str) -> argparse.Namespace:
    return U.create_parser(required_true=False).parse_args(["--gpu", "0", *options])


# nvenc codecs use qp instead of crf, but crf is accepted and passed as qp if qp isn't set for backward compatibility
@pytest.mark.parametrize("codec", ["h264_nvenc", "hevc_nvenc"])
def test_nvenc_qp_falls_back_to_crf(codec: str) -> None:
    options = U.make_video_codec_option(_args("--video-codec", codec, "--crf", "10"))
    assert options["qp"] == "10"
    options = U.make_video_codec_option(_args("--video-codec", codec, "--crf", "10", "--qp", "0"))
    assert options["qp"] == "0"


# Other codecs get the level multiplied by 10 (e.g. 51 for 5.1).
# For NVENC, the number is different for each codec, so the level is passed by name.
# https://github.com/FFmpeg/FFmpeg/blob/n9.0.2/libavcodec/nvenc_hevc.c#L70
@pytest.mark.parametrize("codec", ["h264_nvenc", "hevc_nvenc"])
def test_nvenc_level_is_passed_by_name(codec: str) -> None:
    options = U.make_video_codec_option(_args("--video-codec", codec, "--profile-level", "5.1"))
    assert options["level"] == "5.1"
