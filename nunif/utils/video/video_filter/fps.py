from collections.abc import Iterator
from fractions import Fraction

import av


class FPSFilter:
    """
    FPS filter Python implementation with behavior equivalent to the ffmpeg fps filter.
    Note that this overwrites the frame.pts and frame.time_base of the input frame
    in place as each frame is yielded.
    """

    target_fps: Fraction
    input_time_base: Fraction
    output_time_base: Fraction
    default_duration: int
    frames_out: int | None
    last_frame: av.VideoFrame | None

    def __init__(self, fps: Fraction, stream_time_base: Fraction, stream_fps: Fraction):
        assert isinstance(fps, Fraction)
        assert isinstance(stream_fps, Fraction)
        self.target_fps = fps
        self.input_time_base = stream_time_base
        self.output_time_base = 1 / self.target_fps
        self.default_duration = int(1 / (stream_fps * self.input_time_base))
        self.frames_out = None
        self.last_frame = None

    def _create_out_frame(self, src_frame: av.VideoFrame, pts: int) -> av.VideoFrame:
        # Keep original DTS if we want to match pyav's potentially inconsistent behavior
        # or set to None if that's what pyav does.
        # src_frame.dts = src_frame.dts
        src_frame.pts = pts
        src_frame.time_base = self.output_time_base
        return src_frame

    def _iter_out_frames(self, src_frame: av.VideoFrame, start_pts: int, nb_frames: int) -> Iterator[av.VideoFrame]:
        for pts in range(start_pts, start_pts + nb_frames):
            yield self._create_out_frame(src_frame, pts)

    def update(self, frame: av.VideoFrame) -> Iterator[av.VideoFrame]:
        # Assume frame.pts is never None here
        assert frame.pts is not None
        time_seconds = frame.pts * self.input_time_base
        expected_total_out = int(time_seconds * self.target_fps + Fraction(1, 2))

        if self.frames_out is None:
            self.frames_out = expected_total_out

        last_frame = self.last_frame
        self.last_frame = frame

        if last_frame is not None:
            nb_frames = expected_total_out - self.frames_out
            if nb_frames > 0:
                start_pts = self.frames_out
                self.frames_out += nb_frames
                return self._iter_out_frames(last_frame, start_pts, nb_frames)
        return iter(())

    def flush(self) -> Iterator[av.VideoFrame]:
        if self.last_frame is None:
            return iter(())

        last_frame = self.last_frame
        self.last_frame = None  # Free the reference to the last frame

        assert last_frame.pts is not None
        duration = last_frame.duration if last_frame.duration else self.default_duration
        time_seconds = (last_frame.pts + duration) * self.input_time_base
        expected_total_out = int(time_seconds * self.target_fps + Fraction(1, 2))

        if self.frames_out is not None:
            nb_frames = expected_total_out - self.frames_out
            if nb_frames > 0:
                start_pts = self.frames_out
                self.frames_out += nb_frames
                return self._iter_out_frames(last_frame, start_pts, nb_frames)
        return iter(())
