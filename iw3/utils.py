import argparse
import contextlib
import math
import os
import sys
import threading
import traceback
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor as PoolExecutor
from os import path
from typing import Any

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm

import nunif.utils.pil_io as IL
import nunif.utils.shot_boundary_detection as SBD
import nunif.utils.video as VU
from nunif.device import (
    DummyStream,
    create_device,
    create_stream,
    device_context,
    get_current_stream,
    mps_is_available,
    record_stream,
    xpu_is_available,
)
from nunif.initializer import gc_collect
from nunif.models import compile_model
from nunif.models.data_parallel import DeviceSwitchInference
from nunif.utils.autocrop import AutoCrop, AutoCropDummy
from nunif.utils.image_loader import ImageLoader
from nunif.utils.pil_io import load_image_simple
from nunif.utils.ticket_lock import TicketLock
from nunif.utils.ui import TorchHubDir, is_image, is_output_dir, is_text, is_video, list_subdir, make_parent_dir
from nunif.utils.video.hdr_metadata import get_hdr_metadata

from . import export_config
from . import scene_boundary_cache as SceneBoundaryCache
from .anaglyph import apply_anaglyph_redcyan
from .backward_warp import (
    apply_divergence_grid_sample,
    apply_divergence_monobw,
    apply_divergence_nn_LR,
)
from .base_depth_model import BaseDepthModel
from .convergence_estimator import ConvergenceEstimator
from .depth_model_factory import create_depth_model, get_all_depth_models, is_depth_aa_supported
from .dilation import dilate_edge, edge_dilation_is_enabled
from .equirectangular import equirectangular_projection, resolve_equirectangular_size
from .forward_warp import apply_divergence_forward_warp
from .hub_dir import HUB_MODEL_DIR
from .inpaint_utils import INPAINT_MODELS
from .mapper import MAPPER_ALL, get_mapper, resolve_mapper_name
from .stereo_model_factory import create_stereo_model

ROW_FLOW_V2_MAX_DIVERGENCE = 2.5
ROW_FLOW_V3_MAX_DIVERGENCE = 5.0
ROW_FLOW_V2_AUTO_STEP_DIVERGENCE = 2.0
ROW_FLOW_V3_AUTO_STEP_DIVERGENCE = 4.0
IMAGE_IO_QUEUE_MAX = 100


def print_exception(filename):
    e_type, e, tb = sys.exc_info()
    message = getattr(e, "message", str(e))
    print(f"Error: {filename}: {message}", file=sys.stderr)
    traceback.print_tb(tb, file=sys.stderr)


def chunks(array, n):
    for i in range(0, len(array), n):
        yield array[i : i + n]


def to_pil_image(rgb, alpha=None):
    # rgb is already clipped to 0-1
    assert rgb.dtype in {torch.float32, torch.float16}
    im = TF.to_pil_image((rgb * 255).round().to(torch.uint8).cpu())
    if alpha is not None:
        alpha = TF.to_pil_image((alpha * 255).round().to(torch.uint8).cpu())
        im.putalpha(alpha)

    return im


def apply_rgbd(im, depth, mapper):
    height, width = im.shape[-2:]
    left_eye = im
    if mapper is not None:
        depth = get_mapper(mapper)(depth)

    if depth.ndim == 3:
        right_eye = F.interpolate(depth.unsqueeze(0), (height, width), mode="bicubic", antialias=True).squeeze(0)
    else:
        right_eye = F.interpolate(depth, (height, width), mode="bicubic", antialias=True)

    right_eye = right_eye.expand_as(left_eye)
    return left_eye, right_eye


# Filename suffix for VR Player's video format detection
# LRF: full left-right 3D video
FULL_SBS_SUFFIX = "_LRF_Full_SBS"
HALF_SBS_SUFFIX = "_LR"
FULL_TB_SUFFIX = "_TBF_fulltb"
HALF_TB_SUFFIX = "_TB"
CROSS_EYED_SUFFIX = "_RLF_cross"
RGBD_SUFFIX = "_RGBD"  # TODO
HALF_RGBD_SUFFIX = "_HRGBD"  # TODO

VR180_SUFFIX = "_180x180_LR"
ANAGLYPH_SUFFIX = "_redcyan"

# SMB Invalid characters
# Linux SMB replaces file names with random strings if they contain these invalid characters
# So need to remove these for the filenaming rules.
SMB_INVALID_CHARS = '\\/:*?"<>|'


def make_output_filename(input_filename, args, video=False):
    basename = path.splitext(path.basename(input_filename))[0]
    basename = basename.translate({ord(c): ord("_") for c in SMB_INVALID_CHARS})
    if args.vr180:
        auto_detect_suffix = VR180_SUFFIX
    elif args.half_sbs:
        auto_detect_suffix = HALF_SBS_SUFFIX
    elif args.tb:
        auto_detect_suffix = FULL_TB_SUFFIX
    elif args.half_tb:
        auto_detect_suffix = HALF_TB_SUFFIX
    elif args.cross_eyed:
        auto_detect_suffix = CROSS_EYED_SUFFIX
    elif args.anaglyph:
        auto_detect_suffix = ANAGLYPH_SUFFIX + f"_{args.anaglyph}"
    elif args.rgbd:
        auto_detect_suffix = RGBD_SUFFIX
    elif args.half_rgbd:
        auto_detect_suffix = HALF_RGBD_SUFFIX
    else:
        auto_detect_suffix = FULL_SBS_SUFFIX

    def to_deciaml(f, scale, zfill=0):
        s = str(int(f * scale))
        if zfill:
            s = s.zfill(zfill)
        return s

    if args.metadata == "filename":
        if args.resolution:
            resolution = f"{args.resolution}_"
        else:
            resolution = ""
        if args.tta:
            tta = "TTA_"
        else:
            tta = ""
        if args.ema_normalize and video:
            ema = f"_ema{to_deciaml(args.ema_decay, 100, 2)}"
        else:
            ema = ""
        if isinstance(args.edge_dilation, (list, tuple)):
            edge_dilation = "x".join([str(v) for v in args.edge_dilation])
        else:
            edge_dilation = args.edge_dilation
        if args.convergence_mode != "constant":
            convergence_name = "ac"
        else:
            convergence_name = "c"

        metadata = (
            f"_{args.depth_model}_{resolution}{tta}{args.method}_"
            f"d{to_deciaml(args.divergence, 10, 2)}_{convergence_name}{to_deciaml(args.convergence, 10, 2)}_"
            f"di{edge_dilation}_fs{args.foreground_scale}_ipd{to_deciaml(args.ipd_offset, 1)}{ema}"
        )
    else:
        metadata = ""

    return basename + metadata + auto_detect_suffix + (args.video_extension if video else get_image_ext(args.format))


def make_video_codec_option(args, input_path=None):
    if args.video_codec in {"libx264", "libx265", "hevc_nvenc", "h264_nvenc"}:
        options = {"preset": args.preset, "crf": str(args.crf)}

        if args.tune:
            options["tune"] = ",".join(set(args.tune))

        if args.profile_level:
            options["level"] = str(int(float(args.profile_level) * 10))

        if args.video_codec == "libx265":
            x265_params = ["log-level=warning", "high-tier=enabled"]
            if args.profile_level:
                x265_params.append(f"level-idc={int(float(args.profile_level) * 10)}")

            if input_path is not None and args.colorspace in {"auto", "bt2020-tv", "bt2020-pq-tv"}:
                hdr_metadata = get_hdr_metadata(input_path)
                x265_params += hdr_metadata.to_x265_params()

            options["x265-params"] = ":".join(x265_params)
            # print(options)
        elif args.video_codec == "libx264":
            # TODO:
            # if args.tb or args.half_tb:
            #    options["x264-params"] = "frame-packing=4"
            if args.half_sbs:
                options["x264-params"] = "frame-packing=3"
        elif args.video_codec in {"hevc_nvenc", "h264_nvenc"}:
            options["rc"] = "constqp"
            options["qp"] = str(args.crf)
            if torch.cuda.is_available() and args.gpu[0] >= 0:
                options["gpu"] = str(args.gpu[0])
    elif args.video_codec in {"h264_qsv", "hevc_qsv"}:
        options = {"preset": args.preset, "crf": str(args.crf), "global_quality": str(args.crf)}
    elif args.video_codec in {"h264_amf", "hevc_amf", "av1_amf"}:
        # AMF hardware encoders (AMD GPU)
        # Map GUI controls: crf -> qp, preset -> quality
        options = {
            "rc": "cqp",
            "qp": str(args.crf),
            "quality": args.preset,
            # Quality-oriented defaults (see AMD AMF recommended settings)
            "usage": "transcoding",
            "aq_mode": "caq",
        }
        if args.tune:
            options["tune"] = ",".join(set(args.tune))

        if args.profile_level:
            options["level"] = str(int(float(args.profile_level) * 10))

        if args.video_codec in {"hevc_amf", "av1_amf"}:
            options["header_insertion_mode"] = "gop"
        if args.video_codec == "av1_amf":
            options["max_b_frames"] = "2"
            options["high_motion_quality_boost_enable"] = "true"
    elif args.video_codec in {"h264_vaapi", "hevc_vaapi", "av1_vaapi"}:
        # VAAPI: qp, rc_mode=CQP; preset is mapped to VAAPI "preset" by
        # ffmpeg (1=veryfast, 7=veryslow, "medium" is also accepted).
        options = {
            "rc_mode": "CQP",
            "qp": str(args.crf),
        }
        if args.tune:
            options["tune"] = ",".join(set(args.tune))

        if args.profile_level:
            options["level"] = str(int(float(args.profile_level) * 10))
    elif args.video_codec == "libopenh264":
        # NOTE: It seems libopenh264 does not support most options.
        options = {"b": args.video_bitrate}
    elif args.video_codec == "libvpx-vp9":
        options = {
            "crf": str(args.crf),
            "b": "0",
            "row-mt": "1",
            "cpu-used": VU.vpx_preset_to_cpu_used(getattr(args, "preset", "medium")),
        }
    else:
        options = {}

    if args.video_codec == "libvpx-vp9" and VU.pix_fmt_has_alpha(args.pix_fmt):
        options["auto-alt-ref"] = "0"
        options["alpha_mode"] = "1"

    return options


def get_image_ext(format):
    if format == "png":
        return ".png"
    elif format == "webp":
        return ".webp"
    elif format == "jpeg":
        return ".jpg"
    elif format == "jxl":
        return ".jxl"
    else:
        raise NotImplementedError(format)


def save_image(im, output_filename, format="png", png_info=None, png_compress_level=6, quality: int | None = None):
    # quality: 1-100 for jpeg/webp/jxl. 100 means lossless for webp/jxl.
    # None keeps the legacy defaults (jpeg quality 95, webp/jxl lossless).
    if quality is not None and not 1 <= quality <= 100:
        raise ValueError(f"quality must be between 1 and 100: {quality}")
    if format == "png":
        options = {
            "compress_level": png_compress_level,
            "pnginfo": png_info,
        }
    elif format == "webp":
        if quality is None or quality >= 100:
            options = {"quality": 95, "method": 4, "lossless": True}
        else:
            options = {"quality": quality, "method": 4, "lossless": False}
    elif format == "jpeg":
        options = {
            "quality": 95 if quality is None else quality,
            "subsampling": "4:2:0",
        }
        if im.mode == "RGBA":
            im = im.convert("RGB")
    elif format == "jxl":
        IL.ensure_jpeg_xl()
        if IL.JPEG_XL_BACKEND == "pylibjxl" and im.mode in {"I", "I;16"}:
            # pylibjxl only writes 8bit JXL
            im = IL.convert_i2l(im)
        if quality is None or quality >= 100:
            options = {"lossless": True}
        else:
            options = {"quality": quality, "lossless": False}
    else:
        raise NotImplementedError(format)

    im.save(output_filename, format=format, **options)


def resolve_image_format(output_filename, default_format="png"):
    ext = path.splitext(output_filename)[-1].lower()
    if ext == ".png":
        return "png"
    elif ext == ".webp":
        return "webp"
    elif ext in {".jpg", ".jpeg"}:
        return "jpeg"
    elif ext == ".jxl":
        return "jxl"
    return default_format


DEFAULT_FILL_COLOR = (0.4, 0.5, 0.6)
GREEN_FILL_COLOR = (0.0, 1.0, 0.0)


def apply_alpha_fill(rgb, alpha, color=DEFAULT_FILL_COLOR):
    if alpha is None:
        return rgb
    if torch.is_tensor(color):
        fill = color.to(dtype=rgb.dtype, device=rgb.device)
    elif isinstance(color, (int, float)):
        fill = torch.tensor(color, dtype=rgb.dtype, device=rgb.device)
    else:
        fill = torch.tensor(color, dtype=rgb.dtype, device=rgb.device).view(3, 1, 1)

    if rgb.ndim == 4 and fill.ndim == 3:
        fill = fill.unsqueeze(0)
    return torch.where(alpha <= (0.5 / 255.0), fill, rgb)


def extract_image_rgb_alpha(im, device):
    rgb, alpha = IL.to_tensor(im, return_alpha=True)
    rgb = rgb.to(device)
    if rgb.shape[0] == 1:
        rgb = rgb.repeat(3, 1, 1)
    if alpha is not None and torch.all(alpha == 1.0):
        alpha = None
    if alpha is not None:
        alpha = alpha.to(device)
    return rgb, alpha


def load_image_rgb_alpha(filename, device, exif_transpose=True):
    im, _ = IL.load_image(filename, color="rgb", exif_transpose=exif_transpose, keep_alpha=True)
    if im is None:
        raise RuntimeError(f"Unable to load image: {filename}")
    return extract_image_rgb_alpha(im, device)


def tensor_to_pil(rgb, format="png", alpha=None):
    if isinstance(rgb, Image.Image):
        return rgb
    if rgb.shape[0] == 4 and alpha is None:
        alpha = rgb[3:]
        rgb = rgb[:3]
    if format in {"jpeg", "jpg"}:
        if alpha is not None:
            rgb = apply_alpha_fill(rgb, alpha, color=GREEN_FILL_COLOR)
            alpha = None
    return to_pil_image(rgb, alpha=alpha)


def save_tensor_image(
    rgb, output_filename, format="png", png_info=None, alpha=None, png_compress_level=6, quality=None
):
    im = tensor_to_pil(rgb, format=format, alpha=alpha)
    save_image(
        im, output_filename, format=format, png_info=png_info, png_compress_level=png_compress_level, quality=quality
    )


def preprocess_image(x, args):
    if args.rotate_left:
        x = torch.rot90(x, 1, (-2, -1))
    elif args.rotate_right:
        x = torch.rot90(x, 3, (-2, -1))

    h, w = x.shape[-2:]
    new_w, new_h = w, h
    if args.max_output_height is not None and new_h > args.max_output_height:
        new_w = int(args.max_output_height / new_h * new_w)
        new_h = args.max_output_height
        # only apply max height
    if new_w != w or new_h != h:
        new_h -= new_h % 2
        new_w -= new_w % 2
        if x.ndim == 3:
            x = F.interpolate(
                x.unsqueeze(0), (new_h, new_w), mode="bicubic", antialias=True, align_corners=True
            ).squeeze(0)
        elif x.ndim == 4:
            x = F.interpolate(x, (new_h, new_w), mode="bicubic", antialias=True, align_corners=True)

        x = torch.clamp(x, 0, 1)

    return x


def add_preprocess_vf(vf_org, args) -> str:
    vf = []

    # Rotation
    if getattr(args, "rotate_left", False):
        vf.append("transpose=2")
    elif getattr(args, "rotate_right", False):
        vf.append("transpose=1")

    # Max height scaling and even-dimension fix
    max_h = getattr(args, "max_output_height", None)
    if max_h is not None:
        target_h = (max_h // 2) * 2
        vf.append(f"scale=if(gt(ih\\,{max_h})\\,-2\\,iw):if(gt(ih\\,{max_h})\\,{target_h}\\,ih):flags=bicubic")

    if vf:
        if vf_org:
            vf_added = vf_org + "," + ",".join(vf)
        else:
            vf_added = ",".join(vf)
        return vf_added
    else:
        return vf_org


def apply_divergence(
    depth,
    im,
    args,
    side_model,
    reset_pts=None,
    convergence=None,
    return_convergence=False,
    alpha=None,
):
    batch = True
    if depth.ndim != 4:
        # CHW
        depth = depth.unsqueeze(0)
        im = im.unsqueeze(0)
        if alpha is not None:
            alpha = alpha.unsqueeze(0)
        batch = False
    else:
        # BCHW
        pass

    if convergence is not None:
        depth = get_mapper(args.mapper)(depth)
    elif args.state["convergence_model"] is not None:
        convergence = args.state["convergence_model"](im, depth, reset_pts=reset_pts)
        mapper_fn = get_mapper(args.mapper)
        convergence = mapper_fn(convergence)
        depth = mapper_fn(depth)
    else:
        convergence = args.convergence
        depth = get_mapper(args.mapper)(depth)

    left_alpha = right_alpha = None
    if args.method == "NULL":
        left_eye, right_eye = im.clone(), im.clone()
        if not batch:
            left_eye = left_eye.squeeze(0)
            right_eye = right_eye.squeeze(0)
    elif args.method in {"grid_sample", "backward"}:
        left_eye, right_eye = apply_divergence_grid_sample(
            im, depth, args.divergence, convergence=convergence, synthetic_view=args.synthetic_view
        )
    elif args.method == "monobw":
        left_eye, right_eye = apply_divergence_monobw(
            side_model,
            im,
            depth,
            divergence=args.divergence,
            convergence=convergence,
            synthetic_view=args.synthetic_view,
            preserve_screen_border=args.preserve_screen_border,
        )
    elif args.method in {"forward", "forward_fill"}:
        left_eye, right_eye = apply_divergence_forward_warp(
            im,
            depth,
            args.divergence,
            convergence=convergence,
            method=args.method,
            synthetic_view=args.synthetic_view,
            width_base=False,
        )
    elif args.method in {"forward_inpaint", "mlbw_l2_inpaint", "monobw_inpaint"}:
        left_eyes = []
        right_eyes = []
        left_alphas = []
        right_alphas = []
        reset_pts = reset_pts if reset_pts is not None else [False] * depth.shape[0]
        for i in range(depth.shape[0]):
            conv_i = convergence[i : i + 1] if torch.is_tensor(convergence) else convergence
            alpha_i = alpha[i : i + 1] if alpha is not None else None
            ret = side_model.infer(
                im[i : i + 1],
                depth[i : i + 1],
                divergence=args.divergence,
                convergence=conv_i,
                preserve_screen_border=args.preserve_screen_border,
                synthetic_view=args.synthetic_view,
                inner_dilation=args.mask_inner_dilation,
                outer_dilation=args.mask_outer_dilation,
                max_width=args.inpaint_max_width,
                enable_amp=not args.disable_amp,
                alpha=alpha_i,
            )
            if len(ret) == 4:
                left_eye, right_eye, l_alpha, r_alpha = ret
            else:
                left_eye, right_eye = ret
                l_alpha = r_alpha = None

            if left_eye is not None:
                left_eyes.append(left_eye)
                right_eyes.append(right_eye)
                if l_alpha is not None and r_alpha is not None:
                    left_alphas.append(l_alpha)
                    right_alphas.append(r_alpha)
            if reset_pts[i]:
                ret = side_model.flush(enable_amp=not args.disable_amp)
                if len(ret) == 4:
                    left_eye, right_eye, l_alpha, r_alpha = ret
                else:
                    left_eye, right_eye = ret
                    l_alpha = r_alpha = None
                if left_eye is not None:
                    left_eyes.append(left_eye)
                    right_eyes.append(right_eye)
                    if l_alpha is not None and r_alpha is not None:
                        left_alphas.append(l_alpha)
                        right_alphas.append(r_alpha)

        if left_eyes:
            if len(left_eyes) == 1:
                left_eye = left_eyes[0]
                right_eye = right_eyes[0]
            else:
                left_eye = torch.cat(left_eyes, dim=0)
                right_eye = torch.cat(right_eyes, dim=0)
            if left_alphas:
                if len(left_alphas) == 1:
                    left_alpha = left_alphas[0]
                    right_alpha = right_alphas[0]
                else:
                    left_alpha = torch.cat(left_alphas, dim=0)
                    right_alpha = torch.cat(right_alphas, dim=0)
        else:
            left_eye = right_eye = None
    else:
        # row_flow*, mlbw*
        if args.stereo_width is not None:
            # NOTE: use src aspect ratio instead of depth aspect ratio
            H, W = im.shape[2:]
            stereo_width = min(W, args.stereo_width)
            if depth.shape[3] != stereo_width:
                new_w = stereo_width
                new_h = int(H * (stereo_width / W))
                depth = F.interpolate(depth, size=(new_h, new_w), mode="bilinear", align_corners=True, antialias=True)
                depth = torch.clamp(depth, 0, 1)
        left_eye, right_eye = apply_divergence_nn_LR(
            side_model,
            im,
            depth,
            args.divergence,
            convergence,
            args.warp_steps,
            synthetic_view=args.synthetic_view,
            preserve_screen_border=args.preserve_screen_border,
            enable_amp=not args.disable_amp,
        )

    if not batch:
        if left_eye is not None:
            left_eye = left_eye.squeeze(0)
        if right_eye is not None:
            right_eye = right_eye.squeeze(0)
        if left_alpha is not None:
            left_alpha = left_alpha.squeeze(0)
        if right_alpha is not None:
            right_alpha = right_alpha.squeeze(0)

    if alpha is not None:
        if return_convergence:
            return left_eye, right_eye, left_alpha, right_alpha, convergence
        else:
            return left_eye, right_eye, left_alpha, right_alpha
    else:
        if return_convergence:
            return left_eye, right_eye, convergence
        else:
            return left_eye, right_eye


def ratio_pad(target_ratio: float, left_eye, right_eye):
    eps = 1e-3
    height, width = left_eye.shape[-2:]
    current_ratio = width / height
    if abs(target_ratio - current_ratio) > eps:
        pad_h = pad_w = 0
        if current_ratio > target_ratio:
            # pad top-bottom
            target_height = round(width / target_ratio)
            pad_h = (target_height - height) // 2
        else:
            # pad left-right
            target_width = round(height * target_ratio)
            pad_w = (target_width - width) // 2
        left_eye = TF.pad(left_eye, (pad_w, pad_h, pad_w, pad_h), padding_mode="constant")
        right_eye = TF.pad(right_eye, (pad_w, pad_h, pad_w, pad_h), padding_mode="constant")
    return left_eye, right_eye


def postprocess_padding(left_eye, right_eye, pad, pad_mode):
    assert pad_mode in {"tblr", "tb", "lr", "16:9", "1:1", "top"}
    if pad_mode in {"tblr", "tb", "lr"}:
        pad_h = pad_w = 0
        if "tb" in pad_mode:
            pad_h = round(left_eye.shape[-2] * pad) // 2
        if "lr" in pad_mode:
            pad_w = round(left_eye.shape[-1] * pad) // 2
        left_eye = TF.pad(left_eye, (pad_w, pad_h, pad_w, pad_h), padding_mode="constant")
        right_eye = TF.pad(right_eye, (pad_w, pad_h, pad_w, pad_h), padding_mode="constant")
    elif pad_mode == "top":
        pad_top = round(left_eye.shape[-2] * pad)
        left_eye = TF.pad(left_eye, (0, pad_top, 0, 0), padding_mode="constant")
        right_eye = TF.pad(right_eye, (0, pad_top, 0, 0), padding_mode="constant")
    elif pad_mode == "16:9":
        # fit to 16:9
        # pad size is ignored
        left_eye, right_eye = ratio_pad(16 / 9, left_eye, right_eye)
    elif pad_mode == "1:1":
        # fit to 1:1
        # pad size is ignored
        left_eye, right_eye = ratio_pad(1 / 1, left_eye, right_eye)

    return left_eye, right_eye


def apply_stereo(x, depth, alpha, args, side_model, reset_pts=None):
    if alpha is not None and args.anaglyph:
        x = x * alpha + (1.0 - alpha)
        alpha = None

    if args.rgbd or args.half_rgbd:
        left_eye, right_eye = apply_rgbd(x, depth, mapper=args.mapper)
        if alpha is not None:
            left_alpha = alpha
            right_alpha = torch.ones_like(alpha)
        else:
            left_alpha = right_alpha = None
    else:
        if alpha is not None and args.method in {"forward_inpaint", "mlbw_l2_inpaint", "monobw_inpaint"}:
            left_eye, right_eye, left_alpha, right_alpha, convergence = apply_divergence(
                depth,
                x,
                args,
                side_model,
                reset_pts=reset_pts,
                return_convergence=True,
                alpha=alpha,
            )
        else:
            left_eye, right_eye, convergence = apply_divergence(
                depth, x, args, side_model, reset_pts=reset_pts, return_convergence=True
            )
            if alpha is not None and left_eye is not None:
                alpha_3ch = alpha.repeat(3, 1, 1) if alpha.ndim == 3 else alpha.repeat(1, 3, 1, 1)
                left_alpha, right_alpha = apply_divergence(
                    depth,
                    alpha_3ch,
                    args,
                    side_model,
                    reset_pts=reset_pts,
                    convergence=convergence,
                )
                if left_alpha is not None:
                    left_alpha = left_alpha.mean(dim=-3, keepdim=True)
                    right_alpha = right_alpha.mean(dim=-3, keepdim=True)
            else:
                left_alpha = right_alpha = None

    return left_eye, right_eye, left_alpha, right_alpha


def postprocess_image(left_eye, right_eye, args, left_alpha=None, right_alpha=None, enable_alpha=True):
    # CHW
    ipd_pad = int(abs(args.ipd_offset) * 0.01 * max(left_eye.shape[-2:]))
    ipd_pad -= ipd_pad % 2
    if ipd_pad > 0 and not (args.rgbd or args.half_rgbd):
        pad_o, pad_i = (ipd_pad * 2, ipd_pad) if args.ipd_offset > 0 else (ipd_pad, ipd_pad * 2)
        left_eye = TF.pad(left_eye, (pad_o, 0, pad_i, 0), padding_mode="constant")
        right_eye = TF.pad(right_eye, (pad_i, 0, pad_o, 0), padding_mode="constant")

    if args.pad is not None or args.pad_mode in {"16:9", "1:1"}:
        left_eye, right_eye = postprocess_padding(left_eye, right_eye, pad=args.pad, pad_mode=args.pad_mode)
    if args.vr180:
        eye_h, eye_w = resolve_equirectangular_size(*left_eye.shape[-2:])
        sbs_h = eye_h * 2 if (args.tb or args.half_tb) else eye_h
        sbs_w = eye_w if (args.tb or args.half_tb) else eye_w * 2
        new_h, new_w = sbs_h, sbs_w
        if args.max_output_height is not None and new_h > args.max_output_height:
            if args.keep_aspect_ratio:
                new_w = int(args.max_output_height / new_h * new_w)
            new_h = args.max_output_height
        if args.max_output_width is not None and new_w > args.max_output_width:
            if args.keep_aspect_ratio:
                new_h = int(args.max_output_width / new_w * new_h)
            new_w = args.max_output_width
        if new_w != sbs_w or new_h != sbs_h:
            new_h -= new_h % 2
            new_w -= new_w % 2
            eye_h = new_h // 2 if (args.tb or args.half_tb) else new_h
            eye_w = new_w if (args.tb or args.half_tb) else new_w // 2
            eye_h -= eye_h % 2
            eye_w -= eye_w % 2

        left_eye = equirectangular_projection(left_eye, device=left_eye.device, output_size=(eye_h, eye_w))
        right_eye = equirectangular_projection(right_eye, device=right_eye.device, output_size=(eye_h, eye_w))
    elif args.half_sbs or args.half_rgbd:
        left_eye = TF.resize(
            left_eye,
            (left_eye.shape[-2], left_eye.shape[-1] // 2),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        right_eye = TF.resize(
            right_eye,
            (right_eye.shape[-2], right_eye.shape[-1] // 2),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
    elif args.half_tb:
        left_eye = TF.resize(
            left_eye,
            (left_eye.shape[-2] // 2, left_eye.shape[-1]),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        right_eye = TF.resize(
            right_eye,
            (right_eye.shape[-2] // 2, right_eye.shape[-1]),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )

    if args.anaglyph is not None:
        # Anaglyph
        sbs = apply_anaglyph_redcyan(left_eye, right_eye, args.anaglyph)
    elif args.tb or args.half_tb:
        # TopBottom
        sbs = torch.cat([left_eye, right_eye], dim=-2)
        sbs.clamp_(0.0, 1.0)
    elif args.cross_eyed:
        # Reverse SideBySide
        sbs = torch.cat([right_eye, left_eye], dim=-1)
        sbs.clamp_(0.0, 1.0)
    else:
        # SideBySide or RGBD
        sbs = torch.cat([left_eye, right_eye], dim=-1)
        sbs.clamp_(0.0, 1.0)

    h, w = sbs.shape[-2:]
    new_w, new_h = w, h
    if args.max_output_height is not None and new_h > args.max_output_height:
        if args.keep_aspect_ratio:
            new_w = int(args.max_output_height / new_h * new_w)
        new_h = args.max_output_height
    if args.max_output_width is not None and new_w > args.max_output_width:
        if args.keep_aspect_ratio:
            new_h = int(args.max_output_width / new_w * new_h)
        new_w = args.max_output_width
    if new_w != w or new_h != h:
        new_h -= new_h % 2
        new_w -= new_w % 2
        sbs = TF.resize(sbs, (new_h, new_w), interpolation=InterpolationMode.BICUBIC, antialias=True)
        sbs.clamp_(0, 1)

    if left_alpha is not None and right_alpha is not None and not args.anaglyph:
        if left_alpha.shape[-3] > 1:
            left_alpha = left_alpha.mean(dim=-3, keepdim=True)
            right_alpha = right_alpha.mean(dim=-3, keepdim=True)
        sbs_alpha = postprocess_image(left_alpha, right_alpha, args)
        if enable_alpha:
            sbs = torch.cat([sbs, sbs_alpha], dim=-3)
        else:
            sbs = apply_alpha_fill(sbs, sbs_alpha, color=GREEN_FILL_COLOR)

    return sbs


def process_image(
    x,
    args,
    depth_model,
    side_model,
    skip_autocrop=None,
    autocrop_uncrop=False,
    alpha=None,
    fill_color=DEFAULT_FILL_COLOR,
):
    assert depth_model.get_ema_buffer_size() == 1

    with torch.inference_mode():
        x = preprocess_image(x, args)
        if alpha is not None:
            alpha = preprocess_image(alpha, args)
            depth_x = apply_alpha_fill(x, alpha, fill_color)
        else:
            depth_x = x

        if args.autocrop is None or skip_autocrop:
            autocrop = AutoCropDummy()
        else:
            autocrop = AutoCrop.from_image(depth_x, mode=args.autocrop, uncrop_enabled=autocrop_uncrop)

        x = autocrop.crop(x)
        if alpha is not None:
            alpha = autocrop.crop(alpha)
            depth_x = autocrop.crop(depth_x)
        else:
            depth_x = x

        if depth_model.is_matting():
            out = depth_model.infer(
                depth_x,
                tta=args.tta,
                low_vram=args.low_vram,
                enable_amp=not args.disable_amp,
                edge_dilation=args.edge_dilation,
                depth_aa=args.depth_aa,
                alpha=alpha,
            )
            assert isinstance(out, (tuple, list)) and len(out) == 2
            depth, mask = out
            if mask.shape[-2:] != x.shape[-2:]:
                mask = F.interpolate(
                    mask.unsqueeze(0),
                    size=x.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                ).squeeze(0)
            if alpha is not None:
                alpha = alpha * mask
            else:
                alpha = mask
            depth = depth_model.minmax_normalize_chw(depth)
        else:
            depth = depth_model.infer(
                depth_x,
                tta=args.tta,
                low_vram=args.low_vram,
                enable_amp=not args.disable_amp,
                edge_dilation=args.edge_dilation,
                depth_aa=args.depth_aa,
                alpha=alpha,
            )
            depth = depth_model.minmax_normalize_chw(depth)

        left_eye, right_eye, left_alpha, right_alpha = apply_stereo(x, depth, alpha, args, side_model)
        assert left_eye is not None
        left_eye = autocrop.uncrop(left_eye)
        right_eye = autocrop.uncrop(right_eye)
        if left_alpha is not None:
            left_alpha = autocrop.uncrop(left_alpha)
            right_alpha = autocrop.uncrop(right_alpha)
        sbs = postprocess_image(
            left_eye,
            right_eye,
            args,
            left_alpha=left_alpha,
            right_alpha=right_alpha,
            enable_alpha=args.format not in {"jpeg", "jpg"},
        )
        return sbs


def process_images(files, output_dir, args, depth_model, side_model, title=None):
    # disable ema minmax for each process
    depth_model.disable_ema()
    if side_model is not None and hasattr(side_model, "set_mode"):
        side_model.set_mode("image")
        side_model.reset()
    if args.state["convergence_model"] is not None:
        args.state["convergence_model"].reset(enable_ema=False)

    os.makedirs(output_dir, exist_ok=True)

    if args.resume:
        # skip existing output files
        remaining_files = []
        existing_files = []
        for fn in files:
            output_filename = path.join(output_dir, make_output_filename(path.basename(fn), args, video=False))
            if not path.exists(output_filename):
                remaining_files.append(fn)
            else:
                existing_files.append(fn)
        if existing_files:
            # The last file may be corrupt, so process it again
            remaining_files.insert(0, existing_files[0])
        files = remaining_files

    loader = ImageLoader(
        files=files,
        load_func=IL.load_image,
        load_func_kwargs=dict(color="rgb", exif_transpose=not args.disable_exif_transpose, keep_alpha=True),
    )

    futures = deque()
    tqdm_fn = args.state["tqdm_fn"] or tqdm
    pbar = tqdm_fn(ncols=80, total=len(files), desc=title)
    stop_event = args.state["stop_event"]
    suspend_event = args.state["suspend_event"]

    max_workers = max(args.max_workers, 8)
    with PoolExecutor(max_workers=max_workers) as pool, torch.inference_mode():
        for im, meta in loader:
            filename = meta["filename"]
            output_filename = path.join(output_dir, make_output_filename(filename, args, video=False))
            if im is None:
                pbar.update(1)
                continue

            rgb, alpha = extract_image_rgb_alpha(im, device=args.state["device"])
            output = process_image(rgb, args, depth_model, side_model, alpha=alpha)
            output_im = tensor_to_pil(output, format=args.format)
            f = pool.submit(save_image, output_im, output_filename, format=args.format, quality=args.image_quality)
            # f.result() # for debug

            futures.append(f)
            pbar.update(1)
            if suspend_event is not None:
                suspend_event.wait()
            if stop_event is not None and stop_event.is_set():
                break
            while len(futures) >= IMAGE_IO_QUEUE_MAX:
                futures.popleft().result()
        for f in futures:
            f.result()
        futures.clear()
    pbar.close()


# video callbacks


def extract_frame_rgb_alpha(frame, device):
    if torch.is_tensor(frame):
        t = frame.to(device)
    else:
        t = VU.to_tensor(frame, device=device)

    if t.shape[0] == 4:
        rgb = t[:3]
        alpha = t[3:4]
        if torch.all(alpha == 1.0):
            alpha = None
        return rgb, alpha
    else:
        return t, None


def bind_single_frame_callback(depth_model, side_model, segment_pts, args):
    src_queue = []
    mask_queue = []
    device = args.state["device"]
    frame_cpu_offload = depth_model.is_buffered() and device.type not in {"cpu", "mps"}
    offload_resource_manager = None

    def _postprocess(depths, flush):
        if frame_cpu_offload and src_queue and isinstance(src_queue[0][0], VU.OffloadedFrame):
            src_queue[0][0].prefetch(device=device)
        for depth in depths:
            x, pts = src_queue.pop(0)
            reset_pts = [pts in segment_pts]
            if isinstance(x, VU.OffloadedFrame):
                if src_queue and isinstance(src_queue[0][0], VU.OffloadedFrame):
                    src_queue[0][0].prefetch(device=device)
                x = x.load(device=args.state["device"])
            elif isinstance(x, av.VideoFrame):
                x = VU.to_tensor(x, device=args.state["device"])
            elif torch.is_tensor(x):
                x = x.to(args.state["device"])
            else:
                x = VU.to_tensor(x, device=args.state["device"])
            assert torch.is_tensor(x)
            if x.shape[0] == 4:
                x, alpha = x[:3], x[3:4]
            else:
                alpha = None

            if mask_queue:
                mask = mask_queue.pop(0).to(x.device)
                if mask.shape[-2:] != x.shape[-2:]:
                    mask = F.interpolate(
                        mask.unsqueeze(0),
                        size=x.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    ).squeeze(0)
                if alpha is not None:
                    alpha = alpha * mask
                else:
                    alpha = mask

            left_eye, right_eye, left_alpha, right_alpha = apply_stereo(
                x, depth, alpha, args, side_model, reset_pts=reset_pts
            )
            if left_eye is not None:
                if left_eye.ndim == 3:
                    out = postprocess_image(
                        left_eye,
                        right_eye,
                        args,
                        left_alpha=left_alpha,
                        right_alpha=right_alpha,
                        enable_alpha=VU.pix_fmt_has_alpha(args.pix_fmt),
                    )
                else:
                    out = [
                        postprocess_image(
                            left,
                            right,
                            args,
                            left_alpha=left_alpha[i] if left_alpha is not None and i < left_alpha.shape[0] else None,
                            right_alpha=right_alpha[i]
                            if right_alpha is not None and i < right_alpha.shape[0]
                            else None,
                            enable_alpha=VU.pix_fmt_has_alpha(args.pix_fmt),
                        )
                        for i, (left, right) in enumerate(zip(left_eye, right_eye))
                    ]
            else:
                out = None

            if not isinstance(out, list):
                if out is not None:
                    out = [out]
                else:
                    out = []

            for o in out:
                yield o

        if flush and hasattr(side_model, "flush"):
            ret = side_model.flush(enable_amp=not args.disable_amp)
            if ret[0] is not None:
                if len(ret) == 4:
                    left_eye, right_eye, left_alpha, right_alpha = ret
                else:
                    left_eye, right_eye = ret
                    left_alpha = right_alpha = None
                if left_eye.ndim == 3:
                    out = postprocess_image(
                        left_eye,
                        right_eye,
                        args,
                        left_alpha=left_alpha,
                        right_alpha=right_alpha,
                        enable_alpha=VU.pix_fmt_has_alpha(args.pix_fmt),
                    )
                    yield out
                else:
                    for i, (left, right) in enumerate(zip(left_eye, right_eye)):
                        l_alpha = left_alpha[i] if left_alpha is not None and i < left_alpha.shape[0] else None
                        r_alpha = right_alpha[i] if right_alpha is not None and i < right_alpha.shape[0] else None
                        out = postprocess_image(
                            left,
                            right,
                            args,
                            left_alpha=l_alpha,
                            right_alpha=r_alpha,
                            enable_alpha=VU.pix_fmt_has_alpha(args.pix_fmt),
                        )
                        yield out

    @torch.inference_mode()
    def _frame_callback(frame):
        nonlocal offload_resource_manager

        if frame is None:
            # flush
            depths = []
            flush_depth = depth_model.flush(
                enable_amp=not args.disable_amp,
                edge_dilation=args.edge_dilation,
                depth_aa=args.depth_aa,
            )
            depths += depth_model.minmax_normalize(flush_depth)
            depths += depth_model.flush_minmax_normalize()
            yield from _postprocess(depths, flush=True)
            return

        offload_dtype = VU.get_source_dtype(frame)
        if offload_dtype == torch.uint16:
            offload_dtype = torch.float16

        x = VU.to_tensor(frame, device=args.state["device"])

        if frame_cpu_offload:
            if isinstance(frame, av.VideoFrame):
                # av.VideoFrame
                src_queue.append((frame, frame.pts))
            else:
                if offload_resource_manager is None:
                    offload_resource_manager = VU.OffloadResourceManager(
                        size=x.shape, dtype=offload_dtype, device=x.device, keep_on_device=args.disable_frame_offload
                    )
                # cpu buffer (gpu buffer with --disable-frame-offload)
                offloaded_frame = VU.OffloadedFrame(
                    x,
                    dtype=offload_dtype,
                    manager=offload_resource_manager,
                )
                src_queue.append((offloaded_frame, frame.pts))
        else:
            # gpu buffer
            src_queue.append((x, frame.pts))

        if x.shape[0] == 4:
            rgb, alpha = x[:3], x[3:4]
            if frame_cpu_offload:
                alpha = alpha.clone()
            x = apply_alpha_fill(rgb, alpha, DEFAULT_FILL_COLOR)
            del rgb
        else:
            alpha = None

        if depth_model.is_matting():
            out = depth_model.infer(
                x,
                tta=args.tta,
                low_vram=args.low_vram,
                enable_amp=not args.disable_amp,
                edge_dilation=args.edge_dilation,
                depth_aa=args.depth_aa,
                streaming=depth_model.is_streaming(),
                alpha=alpha,
            )
            assert isinstance(out, (tuple, list)) and len(out) == 2
            depth, mask = out
            if frame_cpu_offload:
                mask = mask.cpu()
            mask_queue.append(mask)
        else:
            depth = depth_model.infer(
                x,
                tta=args.tta,
                low_vram=args.low_vram,
                enable_amp=not args.disable_amp,
                edge_dilation=args.edge_dilation,
                depth_aa=args.depth_aa,
                streaming=depth_model.is_streaming(),
                alpha=alpha,
            )
        flush = frame.pts in segment_pts
        depths = depth_model.minmax_normalize(depth)
        if flush:
            flush_depth = depth_model.flush(
                enable_amp=not args.disable_amp,
                edge_dilation=args.edge_dilation,
                depth_aa=args.depth_aa,
            )
            depths += depth_model.minmax_normalize(flush_depth)
            depths += depth_model.flush_minmax_normalize()
            depth_model.reset()

        yield from _postprocess(depths, flush=flush)

    return _frame_callback


def bind_batch_frame_callback(depth_model, side_model, segment_pts, args):
    enqueue_ticket_lock = TicketLock()
    dequeue_ticket_lock = TicketLock()
    # Share streams per device by role (enqueue/dequeue) so stateful models and
    # queues allocate and free tensors on the same stream, preventing caching allocator races.
    device_streams = {}
    device_streams_lock = threading.Lock()
    src_queue = []
    mask_queue = []
    minibatch_size = max(args.batch_size // 2, 1) if args.tta else args.batch_size
    frame_cpu_offload = depth_model.is_buffered() and args.state["device"].type not in {"cpu", "mps"}
    offload_resource_manager = None
    use_16bit = VU.pix_fmt_requires_16bit(args.pix_fmt)
    enable_alpha = VU.pix_fmt_has_alpha(args.pix_fmt)

    def _get_device_streams(device):
        key = str(device)
        with device_streams_lock:
            streams = device_streams.get(key)
            if streams is None:
                if args.cuda_stream:
                    streams = (create_stream(device), create_stream(device))
                else:
                    streams = (DummyStream(), DummyStream())
                device_streams[key] = streams
        return streams

    def _get_stream_context(device):
        return device_context(device) if args.cuda_stream else contextlib.nullcontext()

    def _postprocess_stereo_frames(left_eyes, right_eyes, left_alphas=None, right_alphas=None):
        if left_eyes is None:
            return []
        frames = []
        for i in range(left_eyes.shape[0]):
            left_alpha = left_alphas[i] if left_alphas is not None and i < left_alphas.shape[0] else None
            right_alpha = right_alphas[i] if right_alphas is not None and i < right_alphas.shape[0] else None
            frames.append(
                postprocess_image(
                    left_eyes[i],
                    right_eyes[i],
                    args,
                    left_alpha=left_alpha,
                    right_alpha=right_alpha,
                    enable_alpha=enable_alpha,
                )
            )
        return frames

    @torch.inference_mode()
    def _postprocess_chunk(depths, device, dequeue_stream):
        if isinstance(depths, list):
            for d in depths:
                record_stream(d, dequeue_stream)
            depths = torch.stack([d.to(device) for d in depths])
        else:
            record_stream(depths, dequeue_stream)
            depths = depths.to(device)

        if frame_cpu_offload and src_queue and isinstance(src_queue[0][0], VU.OffloadedFrame):
            src_queue[0][0].prefetch(device=device)

        x_srcs = []
        pts = []
        for _ in range(len(depths)):
            x_src, t = src_queue.pop(0)
            if frame_cpu_offload:
                if src_queue and isinstance(src_queue[0][0], VU.OffloadedFrame):
                    src_queue[0][0].prefetch(device=device)
                x_srcs.append(x_src.load(device=device))
            else:
                record_stream(x_src, dequeue_stream)
                x_srcs.append(x_src.to(device))
            pts.append(t)
        x_srcs = torch.stack(x_srcs)
        if x_srcs.shape[1] == 4:
            alpha_srcs = x_srcs[:, 3:4]
            x_srcs = x_srcs[:, :3]
        else:
            alpha_srcs = None

        if mask_queue:
            B = x_srcs.shape[0]
            masks = []
            for _ in range(B):
                m = mask_queue.pop(0)
                record_stream(m, dequeue_stream)
                masks.append(m.to(x_srcs.device))
            mask_batch = torch.stack(masks)
            if mask_batch.shape[-2:] != x_srcs.shape[-2:]:
                mask_batch = F.interpolate(
                    mask_batch,
                    size=x_srcs.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
            if alpha_srcs is not None:
                alpha_srcs = alpha_srcs * mask_batch
            else:
                alpha_srcs = mask_batch

        reset_pts = [t in segment_pts for t in pts]
        left_eyes, right_eyes, left_alphas, right_alphas = apply_stereo(
            x_srcs, depths, alpha_srcs, args, side_model, reset_pts=reset_pts
        )
        return _postprocess_stereo_frames(left_eyes, right_eyes, left_alphas, right_alphas)

    def _postprocess(depth_list, dequeue_ticket_id, flush, device, enqueue_event=None):
        _, dequeue_stream = _get_device_streams(device)
        stream_ctx = _get_stream_context(device)
        caller_stream = get_current_stream(device) if args.cuda_stream else DummyStream()
        # Reorder threads
        with dequeue_ticket_lock(dequeue_ticket_id):
            if enqueue_event is not None:
                with stream_ctx:
                    dequeue_stream.wait_event(enqueue_event)

            for depths in chunks(depth_list, minibatch_size):
                with stream_ctx, dequeue_stream:
                    batch_frames = _postprocess_chunk(depths, device, dequeue_stream)
                dequeue_stream.synchronize()
                for frame in batch_frames:
                    record_stream(frame, caller_stream)
                yield from batch_frames

            if flush and hasattr(side_model, "flush"):
                with torch.inference_mode(), stream_ctx, dequeue_stream:
                    ret = side_model.flush(enable_amp=not args.disable_amp)
                    if len(ret) == 4:
                        left_eyes, right_eyes, left_alphas, right_alphas = ret
                    else:
                        left_eyes, right_eyes = ret
                        left_alphas = right_alphas = None
                    batch_frames = _postprocess_stereo_frames(left_eyes, right_eyes, left_alphas, right_alphas)
                dequeue_stream.synchronize()
                for frame in batch_frames:
                    record_stream(frame, caller_stream)
                yield from batch_frames

    def _enqueue_src_frames(x, pts):
        nonlocal offload_resource_manager
        if frame_cpu_offload:
            offload_dtype = torch.float16 if use_16bit else torch.uint8
            if offload_resource_manager is None:
                offload_resource_manager = VU.OffloadResourceManager(
                    size=x[0].shape, dtype=offload_dtype, device=x.device, keep_on_device=args.disable_frame_offload
                )
            for i in range(len(pts)):
                offloaded_frame = VU.OffloadedFrame(
                    x[i], dtype=offload_dtype, manager=offload_resource_manager, stream=None
                )
                src_queue.append((offloaded_frame, pts[i]))
        else:
            for i in range(len(pts)):
                src_queue.append((x[i], pts[i]))

    def _infer_depth_batch(x, pts):
        if x.shape[1] == 4:
            alpha_batch = x[:, 3:4]
            if frame_cpu_offload:
                alpha_batch = alpha_batch.clone()
            x = apply_alpha_fill(x[:, :3], alpha_batch, DEFAULT_FILL_COLOR)
        else:
            alpha_batch = None

        if depth_model.is_streaming():
            depth_list = []
            for i in range(x.shape[0]):
                a = alpha_batch[i : i + 1] if alpha_batch is not None else None
                depth = depth_model.infer(
                    x[i : i + 1],
                    tta=args.tta,
                    low_vram=args.low_vram,
                    enable_amp=not args.disable_amp,
                    edge_dilation=args.edge_dilation,
                    depth_aa=args.depth_aa,
                    streaming=True,
                    alpha=a,
                )
                depth_list += depth_model.minmax_normalize(depth)
                if pts[i] in segment_pts:
                    flush_depth = depth_model.flush(
                        enable_amp=not args.disable_amp,
                        edge_dilation=args.edge_dilation,
                        depth_aa=args.depth_aa,
                    )
                    depth_list += depth_model.minmax_normalize(flush_depth)
                    depth_list += depth_model.flush_minmax_normalize()
                    depth_model.reset()
            return depth_list

        out = depth_model.infer(
            x,
            tta=args.tta,
            low_vram=args.low_vram,
            enable_amp=not args.disable_amp,
            edge_dilation=args.edge_dilation,
            depth_aa=args.depth_aa,
            alpha=alpha_batch,
        )
        if depth_model.is_matting():
            assert isinstance(out, (tuple, list)) and len(out) == 2
            depth_batch, mask_batch = out
            for i in range(mask_batch.shape[0]):
                m = mask_batch[i]
                if frame_cpu_offload:
                    m = m.cpu()
                mask_queue.append(m)
        else:
            depth_batch = out
        reset_ema = [t in segment_pts for t in pts]
        return depth_model.minmax_normalize(depth_batch, reset_ema=reset_ema)

    def _batch_infer(x, pts, flush, enqueue_ticket_id, input_event=None):
        device = x.device if x is not None else args.state["device"]
        enqueue_stream, _ = _get_device_streams(device)
        stream_ctx = _get_stream_context(device)
        # Reorder threads
        with enqueue_ticket_lock(enqueue_ticket_id), stream_ctx, enqueue_stream:
            dequeue_ticket_id = dequeue_ticket_lock.new_ticket()
            if flush:
                depth_list = []
                if depth_model.is_streaming():
                    flush_depth = depth_model.flush(
                        enable_amp=not args.disable_amp,
                        edge_dilation=args.edge_dilation,
                        depth_aa=args.depth_aa,
                    )
                    depth_list += depth_model.minmax_normalize(flush_depth)
                depth_list += depth_model.flush_minmax_normalize()
            else:
                if input_event is not None:
                    enqueue_stream.wait_event(input_event)
                record_stream(x, enqueue_stream)
                _enqueue_src_frames(x, pts)
                depth_list = _infer_depth_batch(x, pts)

            enqueue_event = enqueue_stream.record_event()
            return depth_list, dequeue_ticket_id, enqueue_event

    @torch.inference_mode()
    def _cuda_stream_wrapper(preprocess_args):
        x, pts, flush, enqueue_ticket_id, input_event = preprocess_args
        device = args.state["device"] if flush else x.device
        depth_list, dequeue_ticket_id, enqueue_event = _batch_infer(
            x,
            pts,
            flush=flush,
            enqueue_ticket_id=enqueue_ticket_id,
            input_event=input_event,
        )
        results = _postprocess(
            depth_list,
            dequeue_ticket_id=dequeue_ticket_id,
            flush=flush,
            device=device,
            enqueue_event=enqueue_event,
        )
        if flush or len(depth_list) > minibatch_size or any(t in segment_pts for t in pts):
            # Return a generator directly to avoid out-of-memory errors during flush / scene boundary.
            return results
        return [frame for frame in results]

    def _preprocess(x, pts, flush):
        enqueue_ticket_id = enqueue_ticket_lock.new_ticket()
        input_event = None
        if not flush and args.cuda_stream and x is not None:
            with device_context(x.device):
                input_event = get_current_stream(x.device).record_event()
        return (x, pts, flush, enqueue_ticket_id, input_event)

    return _cuda_stream_wrapper, _preprocess


@contextlib.contextmanager
def compile_side_model_context(side_model: Any, args: Any) -> Any:
    if args.compile and side_model is not None and not isinstance(side_model, DeviceSwitchInference):
        if hasattr(side_model, "compile_context"):
            with side_model.compile_context():
                yield side_model
        else:
            yield compile_model(side_model, device=args.state["device"])
    else:
        yield side_model


def try_load_scene_cache(video_path, args):
    if args.scene_cache_file:
        segment_pts = SceneBoundaryCache.try_load_cache_with_filename(
            args.scene_cache_file, video_path, max_fps=args.max_fps, start_time=args.start_time, end_time=args.end_time
        )
    else:
        segment_pts = SceneBoundaryCache.try_load_cache(
            video_path,
            max_fps=args.max_fps,
            start_time=args.start_time,
            end_time=args.end_time,
            cache_dir=args.scene_cache_dir,
        )
    return segment_pts


def save_scene_cache(video_path, segment_pts, args):
    if args.scene_cache_file:
        SceneBoundaryCache.save_cache_with_filename(
            args.scene_cache_file,
            video_path,
            segment_pts,
            max_fps=args.max_fps,
            start_time=args.start_time,
            end_time=args.end_time,
        )
    else:
        SceneBoundaryCache.save_cache(
            video_path,
            segment_pts,
            max_fps=args.max_fps,
            start_time=args.start_time,
            end_time=args.end_time,
            cache_dir=args.scene_cache_dir,
        )


def process_video_full(input_filename, output_path, args, depth_model, side_model):
    use_16bit = VU.pix_fmt_requires_16bit(args.pix_fmt)
    ema_normalize = args.ema_normalize and args.max_fps >= 15
    if ema_normalize:
        depth_model.enable_ema(decay=args.ema_decay, buffer_size=args.ema_buffer)

    output_parent_dir = path.basename(output_path)
    input_parent_dir = path.basename(path.dirname(input_filename))
    if is_output_dir(output_path) or (output_parent_dir != "" and output_parent_dir == input_parent_dir):
        os.makedirs(output_path, exist_ok=True)
        output_filename = path.join(output_path, make_output_filename(path.basename(input_filename), args, video=True))
    else:
        output_filename = output_path

    if (
        # --resume and already processed
        (args.resume and path.exists(output_filename))
        or
        # --skip-error and already terminated with an error
        (args.skip_error and path.exists(VU.make_error_file_path(output_filename)))
    ):
        return  # skip

    if not args.yes and path.exists(output_filename):
        y = input(f"File '{output_filename}' already exists. Overwrite? [y/N]").lower()
        if y not in {"y", "ye", "yes"}:
            return

    make_parent_dir(output_filename)
    if args.scene_detect or args.scene_detect_only:
        segment_pts = None
        if not args.disable_scene_cache:
            segment_pts = try_load_scene_cache(input_filename, args)

        if segment_pts is None:
            with TorchHubDir(HUB_MODEL_DIR):
                segment_pts = SBD.detect_boundary(
                    input_filename,
                    max_fps=args.max_fps,
                    device=args.state["device"],
                    hwaccel=args.hwaccel,
                    disable_software_fallback=args.disable_software_fallback,
                    vaapi_device=args.vaapi_device,
                    start_time=args.start_time,
                    end_time=args.end_time,
                    stop_event=args.state["stop_event"],
                    suspend_event=args.state["suspend_event"],
                    tqdm_fn=args.state["tqdm_fn"],
                    tqdm_title=f"{path.basename(input_filename)}: Scene Boundary Detection",
                )
                if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
                    return
                save_scene_cache(input_filename, segment_pts, args)
            gc_collect()
    else:
        segment_pts = set()
    if args.scene_detect_only:
        return

    if args.autocrop is not None:
        crop = AutoCrop.from_video_file(
            input_filename,
            mode=args.autocrop,
            uncrop_enabled=False,
            vf=args.vf,
            hwaccel=args.hwaccel,
            disable_software_fallback=args.disable_software_fallback,
            vaapi_device=args.vaapi_device,
            device=args.state["device"],
            batch_size=args.batch_size,
            stop_event=args.state["stop_event"],
            suspend_event=args.state["suspend_event"],
            tqdm_fn=args.state["tqdm_fn"],
            tqdm_title=f"{path.basename(input_filename)}: AutoCrop Analysis",
        ).get_crop()
        if crop is not None:
            crop_filter = f"crop=x={crop[0]}:y={crop[1]}:w={crop[2]}:h={crop[3]}"
            video_filter = args.vf + f",{crop_filter}" if args.vf else crop_filter
        else:
            video_filter = args.vf
    else:
        video_filter = args.vf

    # Integrate preprocess_image() logic into vf
    video_filter = add_preprocess_vf(video_filter, args)

    def config_callback(metadata):
        fps = metadata.get_fps()
        if float(fps) > args.max_fps:
            fps = args.max_fps

        return VU.VideoOutputConfig(
            fps=fps,
            container_format=args.video_format,
            video_codec=args.video_codec,
            pix_fmt=args.pix_fmt,
            colorspace=args.colorspace,
            options=make_video_codec_option(args, input_filename),
            container_options={"movflags": "+faststart"} if args.video_format == "mp4" else {},
        )

    if args.low_vram:
        with (
            depth_model.compile_context(enabled=args.compile),
            compile_side_model_context(side_model, args) as side_model,
        ):
            VU.process_video(
                input_filename,
                output_filename,
                config_callback=config_callback,
                frame_callback=bind_single_frame_callback(
                    depth_model=depth_model,
                    side_model=side_model,
                    segment_pts=segment_pts,
                    args=args,
                ),
                vf=video_filter,
                stop_event=args.state["stop_event"],
                suspend_event=args.state["suspend_event"],
                tqdm_fn=args.state["tqdm_fn"],
                title=path.basename(input_filename),
                start_time=args.start_time,
                end_time=args.end_time,
                device=args.state["device"],
                hwaccel=args.hwaccel,
                disable_software_fallback=args.disable_software_fallback,
                vaapi_device=args.vaapi_device,
            )
    else:
        extra_queue = 1 if len(args.state["devices"]) == 1 else 0
        minibatch_size = max(args.batch_size // 2, 1) if args.tta else args.batch_size

        with (
            depth_model.compile_context(enabled=args.compile, force_batch_size=minibatch_size),
            compile_side_model_context(side_model, args) as side_model,
        ):
            frame_callback, preprocess_callback = bind_batch_frame_callback(
                depth_model=depth_model, side_model=side_model, segment_pts=segment_pts, args=args
            )
            frame_callback = VU.FrameCallbackPool(
                frame_callback=frame_callback,
                preprocess_callback=preprocess_callback,
                batch_size=minibatch_size,
                device=args.state["devices"],
                max_workers=args.max_workers,
                max_batch_queue=args.max_workers + extra_queue,
                require_pts=True,
                require_flush=True,
                use_16bit=use_16bit,
            )
            try:
                VU.process_video(
                    input_filename,
                    output_filename,
                    config_callback=config_callback,
                    frame_callback=frame_callback,
                    vf=video_filter,
                    stop_event=args.state["stop_event"],
                    suspend_event=args.state["suspend_event"],
                    tqdm_fn=args.state["tqdm_fn"],
                    title=path.basename(input_filename),
                    start_time=args.start_time,
                    end_time=args.end_time,
                    device=args.state["device"],
                    hwaccel=args.hwaccel,
                    disable_software_fallback=args.disable_software_fallback,
                    vaapi_device=args.vaapi_device,
                )
            finally:
                frame_callback.shutdown()


def process_video_keyframes(input_filename, output_path, args, depth_model, side_model):
    assert not depth_model.is_streaming()

    if is_output_dir(output_path):
        os.makedirs(output_path, exist_ok=True)
        output_filename = path.join(output_path, make_output_filename(path.basename(input_filename), args, video=True))
    else:
        output_filename = output_path

    output_dir = path.join(path.dirname(output_filename), path.splitext(path.basename(output_filename))[0])
    if output_dir.endswith("_LRF"):
        output_dir = output_dir[:-4]
    os.makedirs(output_dir, exist_ok=True)

    max_workers = max(args.max_workers, 8)
    with PoolExecutor(max_workers=max_workers) as pool:
        futures = deque()

        def frame_callback(frame):
            if frame is None:
                return

            x, alpha = extract_frame_rgb_alpha(frame, args.state["device"])
            output = process_image(x, args, depth_model, side_model, alpha=alpha)
            output_filename = path.join(
                output_dir,
                path.basename(output_dir)
                + "_"
                + str(frame.pts).zfill(8)
                + FULL_SBS_SUFFIX
                + get_image_ext(args.format),
            )
            output_im = tensor_to_pil(output, format=args.format)
            f = pool.submit(save_image, output_im, output_filename, format=args.format, quality=args.image_quality)
            futures.append(f)
            while len(futures) >= IMAGE_IO_QUEUE_MAX:
                futures.popleft().result()

        VU.hook_frame(
            input_filename,
            frame_callback=frame_callback,
            keyframe_only=True,
            min_interval_sec=args.keyframe_interval,
            vf=args.vf,
            stop_event=args.state["stop_event"],
            suspend_event=args.state["suspend_event"],
            tqdm_fn=args.state["tqdm_fn"],
            title=path.basename(input_filename),
            start_time=args.start_time,
            end_time=args.end_time,
            device=args.state["device"],
            hwaccel=args.hwaccel,
            disable_software_fallback=args.disable_software_fallback,
            vaapi_device=args.vaapi_device,
        )
        for f in futures:
            f.result()
        futures.clear()


def process_video(input_filename, output_path, args, depth_model, side_model):
    # disable ema minmax for each process
    depth_model.reset()
    depth_model.disable_ema()

    if args.keyframe:
        if side_model is not None and hasattr(side_model, "set_mode"):
            side_model.set_mode("image")
            side_model.reset()
        if args.state["convergence_model"] is not None:
            args.state["convergence_model"].reset(enable_ema=False)

        process_video_keyframes(input_filename, output_path, args, depth_model, side_model)
    else:
        if side_model is not None and hasattr(side_model, "set_mode"):
            side_model.set_mode("video")
            side_model.reset()
        if args.state["convergence_model"] is not None:
            args.state["convergence_model"].reset(enable_ema=True)

        process_video_full(input_filename, output_path, args, depth_model, side_model)


def export_images(input_path, output_dir, args, title=None):
    if path.isdir(input_path):
        files = ImageLoader.listdir(input_path)
        src_rgb_dir = path.normpath(path.abspath(input_path))
    else:
        assert is_image(input_path)
        files = [input_path]
        src_rgb_dir = path.normpath(path.abspath(path.dirname(input_path)))

    if not files:
        # no image files
        return

    if args.export_disparity:
        mapper = "none"
        edge_dilation = args.edge_dilation
        skip_edge_dilation = True
        skip_mapper = True
    else:
        mapper = args.mapper
        edge_dilation = 0
        skip_edge_dilation = False
        skip_mapper = False

    config = export_config.ExportConfig(
        type=export_config.IMAGE_TYPE,
        fps=1,
        mapper=mapper,
        skip_mapper=skip_mapper,
        skip_edge_dilation=skip_edge_dilation,
        user_data={
            "export_options": {
                "depth_model": args.depth_model,
                "export_disparity": args.export_disparity,
                "mapper": args.mapper,
                "edge_dilation": args.edge_dilation,
                "ema_normalize": False,
            }
        },
    )
    config.audio_file = None
    if args.export_depth_only:
        config.rgb_dir = src_rgb_dir
        rgb_dir = src_rgb_dir
    else:
        rgb_dir = path.join(output_dir, config.rgb_dir)
    depth_dir = path.join(output_dir, config.depth_dir)
    config_file = path.join(output_dir, export_config.FILENAME)

    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(rgb_dir, exist_ok=True)
    depth_model = args.state["depth_model"]
    depth_model.disable_ema()

    if args.resume:
        # skip existing depth files
        remaining_files = []
        existing_files = []
        for fn in files:
            basename = path.splitext(path.basename(fn))[0] + ".png"
            depth_file = path.join(depth_dir, basename)
            if not path.exists(depth_file):
                remaining_files.append(fn)
            else:
                existing_files.append(fn)

        if existing_files:
            # The last file may be corrupt, so process it again
            remaining_files.insert(0, existing_files[0])
        files = remaining_files

    loader = ImageLoader(
        files=files,
        load_func=IL.load_image,
        load_func_kwargs=dict(
            color="rgb",
            exif_transpose=not args.disable_exif_transpose,
            keep_alpha=True,
        ),
    )
    futures = deque()
    tqdm_fn = args.state["tqdm_fn"] or tqdm
    pbar = tqdm_fn(ncols=80, total=len(files), desc=title or "Images")
    stop_event = args.state["stop_event"]
    suspend_event = args.state["suspend_event"]

    max_workers = max(args.max_workers, 8)
    with PoolExecutor(max_workers=max_workers) as pool, torch.inference_mode():
        for im, meta in loader:
            basename = path.splitext(path.basename(meta["filename"]))[0] + ".png"
            rgb_file = path.join(rgb_dir, basename)
            depth_file = path.join(depth_dir, basename)
            if im is None:
                pbar.update(1)
                continue

            rgb, alpha = extract_image_rgb_alpha(im, device=args.state["device"])
            rgb = preprocess_image(rgb, args)

            if depth_model.is_matting():
                if alpha is not None:
                    alpha = preprocess_image(alpha, args).clamp(0, 1)
                    depth_x = apply_alpha_fill(rgb, alpha, DEFAULT_FILL_COLOR)
                else:
                    depth_x = rgb
                out = depth_model.infer(
                    depth_x,
                    tta=args.tta,
                    low_vram=args.low_vram,
                    enable_amp=not args.disable_amp,
                    edge_dilation=edge_dilation,
                    depth_aa=args.depth_aa,
                    alpha=alpha,
                )
                assert isinstance(out, (tuple, list)) and len(out) == 2
                depth, mask = out
                if mask.shape[-2:] != rgb.shape[-2:]:
                    mask = F.interpolate(
                        mask.unsqueeze(0),
                        size=rgb.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    ).squeeze(0)
                if alpha is not None:
                    alpha = alpha * mask
                else:
                    alpha = mask
                depth = depth_model.minmax_normalize_chw(depth)
            else:
                if alpha is not None:
                    alpha = preprocess_image(alpha, args).clamp(0, 1)
                    depth_x = apply_alpha_fill(rgb, alpha, DEFAULT_FILL_COLOR)
                else:
                    depth_x = rgb
                depth = depth_model.infer(
                    depth_x,
                    tta=args.tta,
                    low_vram=args.low_vram,
                    enable_amp=not args.disable_amp,
                    edge_dilation=edge_dilation,
                    depth_aa=args.depth_aa,
                    alpha=alpha,
                )
                depth = depth_model.minmax_normalize_chw(depth)

            if args.export_disparity:
                depth = get_mapper(args.mapper)(depth)
            if args.export_depth_fit:
                depth = F.interpolate(
                    depth.unsqueeze(0), size=rgb.shape[-2:], mode="bilinear", antialias=True, align_corners=True
                ).squeeze(0)

            depth_int = depth_model.to_uint16_numpy(depth)
            futures.append(pool.submit(depth_model.save_normalized_depth, depth_int, depth_file))

            if not args.export_depth_only:
                rgb_im = tensor_to_pil(rgb, alpha=alpha)
                futures.append(pool.submit(save_image, rgb_im, rgb_file, png_compress_level=1))

            pbar.update(1)
            if suspend_event is not None:
                suspend_event.wait()
            if stop_event is not None and stop_event.is_set():
                break
            while len(futures) >= IMAGE_IO_QUEUE_MAX:
                futures.popleft().result()

        for f in futures:
            f.result()
        futures.clear()
    pbar.close()
    config.save(config_file)


def get_resume_seq(depth_dir, rgb_dir):
    last_seq = -1
    depth_files = sorted([path.basename(fn) for fn in ImageLoader.listdir(depth_dir)])
    if rgb_dir:
        rgb_files = sorted([path.basename(fn) for fn in ImageLoader.listdir(rgb_dir)])
        if rgb_files and depth_files:
            last_seq = int(path.splitext(min(rgb_files[-1], depth_files[-1]))[0], 10)
    else:
        if depth_files:
            last_seq = int(path.splitext(depth_files[-1])[0], 10)

    return last_seq


# export callbacks


def bind_export_single_frame_callback(depth_model, segment_pts, rgb_dir, depth_dir, pool, args, resume_seq=-1):
    batch_queue = []
    pts_queue = []
    src_queue = []
    mask_queue = []
    futures = deque()
    device = args.state["device"]
    offload_resource_manager = None
    batch_size = 1 if args.low_vram else args.batch_size

    if args.export_disparity:
        edge_dilation = args.edge_dilation
    else:
        edge_dilation = 0

    def _postprocess(depths):
        for depth in depths:
            x, x_shape, pts = src_queue.pop(0)

            if args.export_disparity:
                depth = get_mapper(args.mapper)(depth)
            if args.export_depth_fit:
                depth = TF.resize(
                    depth, size=(x_shape[-2], x_shape[-1]), interpolation=InterpolationMode.BILINEAR, antialias=True
                )
            seq = str(pts).zfill(8)
            depth_int = depth_model.to_uint16_numpy(depth)
            futures.append(
                pool.submit(depth_model.save_normalized_depth, depth_int, path.join(depth_dir, f"{seq}.png"))
            )
            if not args.export_depth_only:
                assert x is not None
                x_buffer = x.cpu_buffer()
                if mask_queue:
                    mask = mask_queue.pop(0).cpu()
                    if mask.ndim == 2:
                        mask = mask.unsqueeze(0)
                    if mask.shape[-2:] != x_buffer.shape[-2:]:
                        mask = TF.resize(
                            mask,
                            size=(x_buffer.shape[-2], x_buffer.shape[-1]),
                            interpolation=InterpolationMode.BILINEAR,
                            antialias=True,
                        )
                    mask_u8 = (mask * 255.0).clamp(0, 255).to(torch.uint8)
                    if x_buffer.shape[0] == 4:
                        orig_alpha = x_buffer[3:4].to(torch.float32) / 255.0
                        combined_alpha = (orig_alpha * mask * 255.0).clamp(0, 255).to(torch.uint8)
                        x_buffer = torch.cat([x_buffer[:3], combined_alpha], dim=0)
                    else:
                        x_buffer = torch.cat([x_buffer[:3], mask_u8], dim=0)
                im_numpy = x_buffer.permute(1, 2, 0).numpy()
                im = Image.fromarray(im_numpy)
                futures.append(pool.submit(save_image, im, path.join(rgb_dir, f"{seq}.png"), png_compress_level=1))

            while len(futures) >= IMAGE_IO_QUEUE_MAX:
                futures.popleft().result()

        return None

    def _batch_infer():
        x = torch.stack(batch_queue)
        batch_queue.clear()
        if x.shape[1] == 4:
            alpha_batch = x[:, 3:4].clone()
            x = apply_alpha_fill(x[:, :3], alpha_batch, DEFAULT_FILL_COLOR)
        else:
            alpha_batch = None

        if depth_model.is_streaming():
            depth_list = []
            for i in range(x.shape[0]):
                a = alpha_batch[i : i + 1] if alpha_batch is not None else None
                out = depth_model.infer(
                    x[i : i + 1],
                    tta=args.tta,
                    low_vram=args.low_vram,
                    enable_amp=not args.disable_amp,
                    edge_dilation=edge_dilation,
                    depth_aa=args.depth_aa,
                    streaming=True,
                    alpha=a,
                )
                if out is not None:
                    for d in out:
                        normalized_depth = depth_model.minmax_normalize_chw(d)
                        if normalized_depth is not None:
                            depth_list.append(normalized_depth)
                if pts_queue[i] in segment_pts:
                    flush_depth = depth_model.flush(
                        enable_amp=not args.disable_amp,
                        edge_dilation=edge_dilation,
                        depth_aa=args.depth_aa,
                    )
                    if flush_depth is not None:
                        for d in flush_depth:
                            normalized_depth = depth_model.minmax_normalize_chw(d)
                            if normalized_depth is not None:
                                depth_list.append(normalized_depth)
                    depth_list += depth_model.flush_minmax_normalize()
                    depth_model.reset()
        elif depth_model.is_matting():
            reset_ema = [t in segment_pts for t in pts_queue]
            out = depth_model.infer(
                x,
                tta=args.tta,
                low_vram=args.low_vram,
                enable_amp=not args.disable_amp,
                edge_dilation=edge_dilation,
                depth_aa=args.depth_aa,
                alpha=alpha_batch,
            )
            assert isinstance(out, (tuple, list)) and len(out) == 2
            depth_batch, mask_batch = out
            for i in range(mask_batch.shape[0]):
                mask_queue.append(mask_batch[i].cpu())
            depth_list = depth_model.minmax_normalize(depth_batch, reset_ema=reset_ema)
        else:
            reset_ema = [t in segment_pts for t in pts_queue]
            depth_batch = depth_model.infer(
                x,
                tta=args.tta,
                low_vram=args.low_vram,
                enable_amp=not args.disable_amp,
                edge_dilation=edge_dilation,
                depth_aa=args.depth_aa,
                alpha=alpha_batch,
            )
            depth_list = depth_model.minmax_normalize(depth_batch, reset_ema=reset_ema)

        pts_queue.clear()

        return _postprocess(depth_list)

    @torch.inference_mode()
    def _frame_callback(frame):
        nonlocal offload_resource_manager

        if frame is None:
            # flush
            if batch_queue:
                _batch_infer()
            flush_depth_list = []
            flush_depth = depth_model.flush(
                enable_amp=not args.disable_amp,
                edge_dilation=edge_dilation,
                depth_aa=args.depth_aa,
            )
            if flush_depth is not None:
                for d in flush_depth:
                    normalized_depth = depth_model.minmax_normalize_chw(d)
                    if normalized_depth is not None:
                        flush_depth_list.append(normalized_depth)
            flush_depth_list += depth_model.flush_minmax_normalize()
            ret = _postprocess(flush_depth_list)
            for f in futures:
                f.result()
            futures.clear()
            return ret

        if resume_seq >= 0 and frame.pts is not None and frame.pts <= resume_seq:
            return None

        x = VU.to_tensor(frame, device=device)
        batch_queue.append(x)
        pts_queue.append(frame.pts)

        if args.export_depth_only:
            src_queue.append((None, x.shape, frame.pts))
        else:
            if offload_resource_manager is None:
                offload_resource_manager = VU.OffloadResourceManager(size=x.shape, dtype=torch.uint8, device=x.device)
            offloaded_frame = VU.OffloadedFrame(
                x,
                dtype=torch.uint8,
                manager=offload_resource_manager,
            )
            src_queue.append((offloaded_frame, x.shape, frame.pts))

        if len(batch_queue) == batch_size:
            _batch_infer()

    return _frame_callback


def export_video(input_filename, output_dir, args, title=None):
    basename = path.splitext(path.basename(input_filename))[0]
    title = title or path.basename(input_filename)
    if args.export_disparity:
        mapper = "none"
        skip_edge_dilation = True
        skip_mapper = True
    else:
        mapper = args.mapper
        skip_edge_dilation = False
        skip_mapper = False
    config = export_config.ExportConfig(
        type=export_config.VIDEO_TYPE,
        basename=basename,
        mapper=mapper,
        skip_mapper=skip_mapper,
        skip_edge_dilation=skip_edge_dilation,
        user_data={
            "export_options": {
                "depth_model": args.depth_model,
                "export_disparity": args.export_disparity,
                "export_depth_only": args.export_depth_only,
                "mapper": args.mapper,
                "edge_dilation": args.edge_dilation,
                "depth_aa": args.depth_aa,
                "max_fps": args.max_fps,
                "ema_normalize": args.ema_normalize,
                "ema_decay": args.ema_decay,
                "ema_buffer": args.ema_buffer,
                "scene_detect": args.scene_detect,
            }
        },
    )
    # NOTE: Windows does not allow creating folders with trailing spaces. basename.strip()
    output_dir = path.join(output_dir, basename.strip())
    rgb_dir = path.join(output_dir, config.rgb_dir)
    depth_dir = path.join(output_dir, config.depth_dir)
    audio_file = path.join(output_dir, config.audio_file)
    config_file = path.join(output_dir, export_config.FILENAME)

    if not args.resume and (not args.yes and path.exists(config_file)):
        y = input(f"File '{config_file}' already exists. Overwrite? [y/N]").lower()
        if y not in {"y", "ye", "yes"}:
            return

    if args.export_depth_only:
        rgb_dir = None
        config.rgb_dir = None
    else:
        os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    if args.scene_detect or args.scene_detect_only:
        segment_pts = None
        if not args.disable_scene_cache:
            segment_pts = try_load_scene_cache(input_filename, args)
        if segment_pts is None:
            with TorchHubDir(HUB_MODEL_DIR):
                segment_pts = SBD.detect_boundary(
                    input_filename,
                    max_fps=args.max_fps,
                    device=args.state["device"],
                    hwaccel=args.hwaccel,
                    disable_software_fallback=args.disable_software_fallback,
                    vaapi_device=args.vaapi_device,
                    start_time=args.start_time,
                    end_time=args.end_time,
                    stop_event=args.state["stop_event"],
                    suspend_event=args.state["suspend_event"],
                    tqdm_fn=args.state["tqdm_fn"],
                    tqdm_title=f"{path.basename(input_filename)}: Scene Boundary Detection",
                )
                if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
                    return
                save_scene_cache(input_filename, segment_pts, args)
            gc_collect()
    else:
        segment_pts = set()
    if args.scene_detect_only:
        return

    # TODO: AutoCrop

    config.user_data["scene_boundary"] = ",".join([str(pts).zfill(8) for pts in sorted(list(segment_pts))])

    if args.resume:
        resume_seq = get_resume_seq(depth_dir, rgb_dir) - args.batch_size
    else:
        resume_seq = -1

    if resume_seq > 0 and path.exists(audio_file):
        has_audio = True
    else:
        if args.export_depth_only:
            has_audio = False
        else:
            has_audio = VU.export_audio(
                input_filename,
                audio_file,
                start_time=args.start_time,
                end_time=args.end_time,
                title=f"{title} Audio",
                stop_event=args.state["stop_event"],
                suspend_event=args.state["suspend_event"],
                tqdm_fn=args.state["tqdm_fn"],
            )
    if not has_audio:
        config.audio_file = None

    if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
        return

    # Integrate preprocess_image() logic into vf
    video_filter = add_preprocess_vf(args.vf, args)

    def config_callback(metadata):
        fps = metadata.get_fps()
        if float(fps) > args.max_fps:
            fps = args.max_fps
        config.fps = fps  # update fps

        def state_update_callback(c):
            config.output_colorspace = c.output_colorspace
            config.output_color_primaries = c.output_color_primaries
            config.output_color_trc = c.output_color_trc
            config.source_color_range = c.source_color_range

        video_output_config = VU.VideoOutputConfig(fps=fps, pix_fmt=args.pix_fmt, colorspace=args.colorspace)
        video_output_config.state_updated = state_update_callback

        return video_output_config

    depth_model = args.state["depth_model"]
    depth_model.reset()
    depth_model.disable_ema()
    ema_normalize = args.ema_normalize and args.max_fps >= 15
    if ema_normalize:
        depth_model.enable_ema(decay=args.ema_decay, buffer_size=args.ema_buffer)

    max_workers = max(args.max_workers, 8)
    export_batch_size = 1 if args.low_vram else args.batch_size
    with (
        depth_model.compile_context(enabled=args.compile, force_batch_size=export_batch_size),
        PoolExecutor(max_workers=max_workers) as pool,
    ):
        frame_callback = bind_export_single_frame_callback(
            depth_model=depth_model,
            segment_pts=segment_pts,
            rgb_dir=rgb_dir,
            depth_dir=depth_dir,
            pool=pool,
            args=args,
            resume_seq=resume_seq,
        )

        VU.hook_frame(
            input_filename,
            config_callback=config_callback,
            frame_callback=frame_callback,
            vf=video_filter,
            stop_event=args.state["stop_event"],
            suspend_event=args.state["suspend_event"],
            tqdm_fn=args.state["tqdm_fn"],
            title=title,
            start_time=args.start_time,
            end_time=args.end_time,
            device=args.state["device"],
            hwaccel=args.hwaccel,
            disable_software_fallback=args.disable_software_fallback,
            vaapi_device=args.vaapi_device,
        )
    config.save(config_file)


def process_config_video(config, args, side_model):
    base_dir = path.dirname(args.input)
    rgb_dir, depth_dir, audio_file = config.resolve_paths(base_dir)
    if side_model is not None and hasattr(side_model, "set_mode"):
        side_model.set_mode("video")
        side_model.reset()
    if args.state["convergence_model"] is not None:
        args.state["convergence_model"].reset(enable_ema=True)

    if is_output_dir(args.output):
        os.makedirs(args.output, exist_ok=True)
        basename = config.basename or path.basename(base_dir)
        output_filename = path.join(args.output, make_output_filename(basename, args, video=True))
    else:
        output_filename = args.output
    make_parent_dir(output_filename)

    if args.resume and path.exists(output_filename):
        return
    if not args.yes and path.exists(output_filename):
        y = input(f"File '{output_filename}' already exists. Overwrite? [y/N]").lower()
        if y not in {"y", "ye", "yes"}:
            return

    rgb_files = ImageLoader.listdir(rgb_dir)
    depth_files = ImageLoader.listdir(depth_dir)
    if len(rgb_files) != len(depth_files):
        raise ValueError(f"No match rgb_files={len(rgb_files)} and depth_files={len(depth_files)}")
    if len(rgb_files) == 0:
        raise ValueError(f"{rgb_dir} is empty")

    if "scene_boundary" in config.user_data and isinstance(config.user_data["scene_boundary"], str):
        segment_pts = set(config.user_data["scene_boundary"].split(","))
    else:
        segment_pts = set()

    rgb_loader = ImageLoader(
        files=rgb_files,
        load_func=IL.load_image,
        load_func_kwargs=dict(color="rgb", keep_alpha=True),
    )
    depth_loader = ImageLoader(files=depth_files, load_func=BaseDepthModel.load_depth)

    @torch.inference_mode()
    def batch_callback(x, depths, reset_pts):
        if not config.skip_edge_dilation and edge_dilation_is_enabled(args.edge_dilation):
            # apply --edge-dilation
            depths = dilate_edge(depths, args.edge_dilation)
        if x.shape[1] == 4:
            x, alpha_batch = x[:, :3], x[:, 3:4]
        else:
            alpha_batch = None

        left_eyes, right_eyes, left_alphas, right_alphas = apply_stereo(
            x, depths, alpha_batch, args, side_model, reset_pts=reset_pts
        )

        if left_eyes is not None:
            for i in range(left_eyes.shape[0]):
                left_alpha = left_alphas[i] if left_alphas is not None and i < left_alphas.shape[0] else None
                right_alpha = right_alphas[i] if right_alphas is not None and i < right_alphas.shape[0] else None
                yield postprocess_image(
                    left_eyes[i],
                    right_eyes[i],
                    args,
                    left_alpha=left_alpha,
                    right_alpha=right_alpha,
                    enable_alpha=VU.pix_fmt_has_alpha(args.pix_fmt),
                )

    minibatch_size = max(args.batch_size // 2, 1) if args.tta else args.batch_size

    def generator():
        rgb_batch = []
        depth_batch = []
        reset_pts_batch = []
        for rgb, depth in zip(rgb_loader, depth_loader):
            rgb = TF.to_tensor(rgb[0])
            rgb_batch.append(rgb)
            depth_batch.append(depth[0])
            depth_basename = path.splitext(path.basename(depth[1]["filename"]))[0]
            reset_pts_batch.append(depth_basename in segment_pts)
            if len(rgb_batch) == minibatch_size:
                yield from batch_callback(
                    torch.stack(rgb_batch).to(args.state["device"]),
                    torch.stack(depth_batch).to(args.state["device"]),
                    reset_pts_batch,
                )
                rgb_batch.clear()
                depth_batch.clear()
                reset_pts_batch.clear()

        if rgb_batch:
            yield from batch_callback(
                torch.stack(rgb_batch).to(args.state["device"]),
                torch.stack(depth_batch).to(args.state["device"]),
                reset_pts_batch,
            )
            rgb_batch.clear()
            depth_batch.clear()
            reset_pts_batch.clear()

        if hasattr(side_model, "flush"):
            ret = side_model.flush(enable_amp=not args.disable_amp)
            if ret[0] is not None:
                if len(ret) == 4:
                    left_eyes, right_eyes, left_alphas, right_alphas = ret
                else:
                    left_eyes, right_eyes = ret
                    left_alphas = right_alphas = None
                for i in range(left_eyes.shape[0]):
                    l_alpha = left_alphas[i] if left_alphas is not None and i < left_alphas.shape[0] else None
                    r_alpha = right_alphas[i] if right_alphas is not None and i < right_alphas.shape[0] else None
                    yield postprocess_image(
                        left_eyes[i],
                        right_eyes[i],
                        args,
                        left_alpha=l_alpha,
                        right_alpha=r_alpha,
                        enable_alpha=VU.pix_fmt_has_alpha(args.pix_fmt),
                    )

    video_config = VU.VideoOutputConfig(
        fps=config.fps,  # use config.fps, ignore args.max_fps
        container_format=args.video_format,
        video_codec=args.video_codec,
        pix_fmt=args.pix_fmt,
        colorspace=args.colorspace,
        options=make_video_codec_option(args),
        container_options={"movflags": "+faststart"} if args.video_format == "mp4" else {},
    )
    video_config.output_colorspace = config.output_colorspace
    video_config.output_color_trc = config.output_color_trc
    video_config.output_color_primaries = config.output_color_primaries
    video_config.source_color_range = config.source_color_range

    original_mapper = args.mapper
    try:
        if config.skip_mapper:
            # force use "none" mapper
            args.mapper = "none"
        else:
            if config.mapper is not None:
                # use specified mapper from config
                # NOTE: override args
                args.mapper = config.mapper
            else:
                # when config.mapper is not defined, use args.mapper
                # TODO: It can be still disputable
                pass
        with compile_side_model_context(side_model, args) as side_model:
            VU.generate_video(
                output_filename,
                generator,
                config=video_config,
                audio_file=audio_file,
                title=path.basename(base_dir),
                total_frames=len(rgb_files),
                stop_event=args.state["stop_event"],
                suspend_event=args.state["suspend_event"],
                tqdm_fn=args.state["tqdm_fn"],
                device=args.state["device"],
                vaapi_device=args.vaapi_device,
            )
    finally:
        args.mapper = original_mapper


def process_config_images(config, args, side_model):
    base_dir = path.dirname(args.input)
    rgb_dir, depth_dir, _ = config.resolve_paths(base_dir)
    if side_model is not None and hasattr(side_model, "set_mode"):
        side_model.set_mode("image")
        side_model.reset()
    if args.state["convergence_model"] is not None:
        args.state["convergence_model"].reset(enable_ema=False)

    def fix_rgb_depth_pair(rgb_files, depth_files):
        rgb_db = {path.splitext(path.basename(fn))[0]: fn for fn in rgb_files}
        depth_db = {path.splitext(path.basename(fn))[0]: fn for fn in depth_files}
        and_keys = sorted(list(rgb_db.keys() & depth_db.keys()))
        rgb_files = [rgb_db[key] for key in and_keys if key in rgb_db]
        depth_files = [depth_db[key] for key in and_keys if key in depth_db]
        return rgb_files, depth_files

    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    rgb_files = ImageLoader.listdir(rgb_dir)
    depth_files = ImageLoader.listdir(depth_dir)

    if args.resume:
        # skip existing output files
        remaining_files = []
        existing_files = []
        for fn in rgb_files:
            output_filename = path.join(output_dir, make_output_filename(path.basename(fn), args, video=False))
            if not path.exists(output_filename):
                remaining_files.append(fn)
            else:
                existing_files.append(fn)
        if existing_files:
            # The last file may be corrupt, so process it again
            remaining_files.insert(0, existing_files[0])
        rgb_files = remaining_files

    rgb_files, depth_files = fix_rgb_depth_pair(rgb_files, depth_files)

    if len(rgb_files) != len(depth_files):
        raise ValueError(f"No match rgb_files={len(rgb_files)} and depth_files={len(depth_files)}")
    if len(rgb_files) == 0:
        raise ValueError(f"{rgb_dir} is empty")

    rgb_loader = ImageLoader(
        files=rgb_files,
        load_func=IL.load_image,
        load_func_kwargs=dict(color="rgb", keep_alpha=True),
    )
    depth_loader = ImageLoader(files=depth_files, load_func=BaseDepthModel.load_depth)

    original_mapper = args.mapper
    try:
        if config.skip_mapper:
            args.mapper = "none"
        else:
            if config.mapper is not None:
                args.mapper = config.mapper
            else:
                pass
        with PoolExecutor(max_workers=4) as pool, torch.inference_mode():
            tqdm_fn = args.state["tqdm_fn"] or tqdm
            pbar = tqdm_fn(ncols=80, total=len(rgb_files), desc="Images")
            stop_event = args.state["stop_event"]
            suspend_event = args.state["suspend_event"]
            futures = deque()
            for (rgb, rgb_meta), (depth, depth_meta) in zip(rgb_loader, depth_loader):
                rgb_filename = path.splitext(path.basename(rgb_meta["filename"]))[0]
                depth_filename = path.splitext(path.basename(depth_meta["filename"]))[0]
                if rgb_filename != depth_filename:
                    raise ValueError(f"No match {rgb_filename} and {depth_filename}")

                rgb, alpha = extract_image_rgb_alpha(rgb, device=args.state["device"])

                depth = depth.to(args.state["device"])
                if not config.skip_edge_dilation and edge_dilation_is_enabled(args.edge_dilation):
                    depth = dilate_edge(depth.unsqueeze(0), args.edge_dilation).squeeze(0)
                left_eye, right_eye, left_alpha, right_alpha = apply_stereo(rgb, depth, alpha, args, side_model)
                sbs = postprocess_image(
                    left_eye,
                    right_eye,
                    args,
                    left_alpha=left_alpha,
                    right_alpha=right_alpha,
                    enable_alpha=args.format not in {"jpeg", "jpg"},
                )

                output_filename = path.join(output_dir, make_output_filename(rgb_filename, args, video=False))
                sbs_im = tensor_to_pil(sbs, format=args.format)
                f = pool.submit(save_image, sbs_im, output_filename, format=args.format, quality=args.image_quality)
                futures.append(f)
                pbar.update(1)
                if suspend_event is not None:
                    suspend_event.wait()
                if stop_event is not None and stop_event.is_set():
                    break
                while len(futures) >= IMAGE_IO_QUEUE_MAX:
                    futures.popleft().result()
            for f in futures:
                f.result()
            futures.clear()
            pbar.close()
    finally:
        args.mapper = original_mapper


def create_parser(required_true=True):
    class Range(object):
        def __init__(self, start, end):
            self.start = start
            self.end = end

        def __eq__(self, other):
            return self.start <= other <= self.end

        def __repr__(self):
            return f"{self.start} <= value <= {self.end}"

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    if torch.cuda.is_available() or mps_is_available() or xpu_is_available():
        default_gpu = 0
    else:
        default_gpu = -1

    parser.add_argument("--input", "-i", type=str, required=required_true, help="input file or directory")
    parser.add_argument("--output", "-o", type=str, required=required_true, help="output file or directory")
    parser.add_argument("--gpu", "-g", type=int, nargs="+", default=[default_gpu], help="GPU device id. -1 for CPU")
    parser.add_argument("--compile", action="store_true", help="compile model if possible")
    parser.add_argument(
        "--method",
        type=str,
        default="row_flow",
        choices=[
            "grid_sample",
            "backward",
            "monobw",
            "monobw_inpaint",
            "forward",
            "forward_fill",
            "forward_inpaint",
            "mlbw_l2",
            "mlbw_l4",
            "mlbw_l2s",
            "mlbw_l4s",
            "mask_mlbw_l2",
            "mlbw_l2_inpaint",
            "row_flow",
            "row_flow_sym",
            "row_flow_v3",
            "row_flow_v3_sym",
            "row_flow_v2",
            "NULL",
        ],
        help="left-right divergence method",
    )
    parser.add_argument(
        "--synthetic-view",
        type=str,
        default="both",
        choices=["both", "right", "left"],
        help=(
            "the side that generates synthetic view."
            "when `right`, the left view will be the original input image/frame"
            " and only the right will be synthesized."
        ),
    )
    parser.add_argument(
        "--preserve-screen-border", action="store_true", help=("force set screen border parallax to zero")
    )
    parser.add_argument(
        "--divergence", "-d", type=float, default=2.0, help=("strength of 3D effect. 0-2 is reasonable value")
    )
    parser.add_argument("--warp-steps", type=int, help=("warp steps for row_flow_v3"))
    parser.add_argument(
        "--convergence",
        "-c",
        type=float,
        default=0.5,
        help=("(normalized) distance of convergence plane(screen position). 0-1 is reasonable value"),
    )
    parser.add_argument(
        "--convergence-mode",
        type=str,
        choices=["constant", "sod_v1"],
        default="constant",
        help=("auto convergence mode"),
    )
    parser.add_argument("--update", action="store_true", help="force update midas models from torch hub")
    parser.add_argument("--recursive", "-r", action="store_true", help="process all subdirectories")
    parser.add_argument("--resume", action="store_true", help="skip processing when the output file already exists")
    parser.add_argument(
        "--skip-error",
        action="store_true",
        help="continue processing even if an error occurs for a specific file during batch processing.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=2, choices=[Range(1, 64)], help="batch size. ignored when --low-vram"
    )
    parser.add_argument(
        "--max-fps", type=float, default=30, help="max framerate for video. output fps = min(fps, --max-fps)"
    )
    parser.add_argument("--profile-level", type=str, help="h264 profile level")
    parser.add_argument(
        "--crf", type=int, default=20, help="constant quality value for video. smaller value is higher quality"
    )
    parser.add_argument("--video-bitrate", type=str, default="8M", help="bitrate option for libopenh264")
    parser.add_argument(
        "--preset",
        type=str,
        default="medium",
        choices=[
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
            "slower",
            "veryslow",
            "placebo",
            "p1",
            "p2",
            "p3",
            "p4",
            "p5",
            "p6",
            "p7",
            "speed",
            "balanced",
            "quality",
            "high_quality",
        ],
        help="encoder preset option for video",
    )
    parser.add_argument(
        "--vaapi-device",
        type=str,
        default=VU.DEFAULT_VAAPI_DEVICE,
        help="VAAPI render node path for h264_vaapi/hevc_vaapi/av1_vaapi",
    )
    parser.add_argument(
        "--tune",
        type=str,
        nargs="+",
        default=[],
        choices=["film", "animation", "grain", "stillimage", "psnr", "fastdecode", "zerolatency"],
        help="encoder tunings option for video",
    )
    parser.add_argument("--yes", "-y", action="store_true", default=False, help="overwrite output files")
    parser.add_argument("--pad", type=float, help="pad_size = round(width * pad) // 2")
    parser.add_argument(
        "--pad-mode", type=str, default="tblr", choices=["tblr", "tb", "lr", "16:9", "1:1", "top"], help="padding mode"
    )
    parser.add_argument(
        "--depth-model",
        type=str,
        default="ZoeD_Any_N",
        choices=get_all_depth_models(),
        help="depth model name",
    )
    parser.add_argument(
        "--remove-bg", action="store_true", help="remove background depth, not recommended for video (DELETED)"
    )
    parser.add_argument("--bg-model", type=str, default="u2net_human_seg", help="rembg model type")
    parser.add_argument("--rotate-left", action="store_true", help="Rotate 90 degrees to the left(counterclockwise)")
    parser.add_argument("--disable-exif-transpose", action="store_true", help="Disable EXIF orientation transpose")
    parser.add_argument("--rotate-right", action="store_true", help="Rotate 90 degrees to the right(clockwise)")
    parser.add_argument("--low-vram", action="store_true", help="disable batch processing for low memory GPU")
    parser.add_argument("--keyframe", action="store_true", help="process only keyframe as image")
    parser.add_argument("--keyframe-interval", type=float, default=4.0, help="keyframe minimum interval (sec)")
    parser.add_argument("--vf", type=str, default="", help="video filter options for ffmpeg.")
    parser.add_argument("--export", action="store_true", help="export depth, frame, audio")
    parser.add_argument(
        "--export-disparity",
        action="store_true",
        help=("export dispary instead of depth. this means applying --mapper and --foreground-scale."),
    )
    parser.add_argument(
        "--export-depth-only", action="store_true", help=("output only depth image and omits rgb image")
    )
    parser.add_argument("--export-depth-fit", action="store_true", help=("fit depth image size to rgb image"))
    parser.add_argument(
        "--mapper",
        type=str,
        choices=MAPPER_ALL,
        help=(
            "(re-)mapper function for depth. "
            "if auto, div_6 for ZoeDepth model, none for DepthAnything/DepthPro model. "
            "directly using this option is not recommended. "
            "use --foreground-scale instead."
        ),
    )
    parser.add_argument(
        "--foreground-scale",
        type=float,
        choices=[Range(-3.0, 3.0)],
        default=0,
        help="foreground scaling level. 0 is disabled",
    )
    parser.add_argument(
        "--mapper-type",
        type=str,
        choices=["div", "mul", "shift"],
        default=None,
        help="mapper type for foreground scaling level",
    )
    parser.add_argument("--vr180", action="store_true", help="output in VR180 format")
    parser.add_argument("--half-sbs", action="store_true", help="output in Half SBS")
    parser.add_argument("--tb", action="store_true", help="output in Full TopBottom")
    parser.add_argument("--half-tb", action="store_true", help="output in Half TopBottom")

    parser.add_argument(
        "--anaglyph",
        type=str,
        nargs="?",
        default=None,
        const="dubois",
        choices=["color", "gray", "half-color", "wimmer", "wimmer2", "dubois", "dubois2"],
        help="output in anaglyph 3d",
    )
    parser.add_argument("--cross-eyed", action="store_true", help="output for cross-eyed viewing")
    parser.add_argument("--rgbd", action="store_true", help="output in RGBD")
    parser.add_argument("--half-rgbd", action="store_true", help="output in Half RGBD")

    parser.add_argument(
        "--pix-fmt",
        type=str,
        default="yuv420p",
        choices=[
            "yuv420p",
            "yuv444p",
            "yuv420p10le",
            "rgb24",
            "gbrp",
            "gbrp10le",
            "gbrp16le",
            "yuva420p",
            "rgba",
            "gbrap",
            "gbrap10le",
            "gbrap16le",
        ],
        help="pixel format (video only)",
    )
    parser.add_argument("--tta", action="store_true", help="Use flip augmentation on depth model")
    parser.add_argument("--disable-amp", action="store_true", help="disable AMP for some special reason")
    parser.add_argument("--cuda-stream", action="store_true", help="use multi cuda stream for each thread/device")
    parser.add_argument(
        "--disable-frame-offload",
        action="store_true",
        help="keep buffered frames (--ema-normalize, video depth models) in VRAM. faster, but uses more VRAM",
    )
    parser.add_argument("--max-output-width", type=int, help="limit output width for cardboard players")
    parser.add_argument("--max-output-height", type=int, help="limit output height for cardboard players")
    parser.add_argument("--keep-aspect-ratio", action="store_true", help="keep aspect ratio when resizing")
    parser.add_argument("--start-time", type=str, help="set the start time offset for video. hh:mm:ss or mm:ss format")
    parser.add_argument("--end-time", type=str, help="set the end time offset for video. hh:mm:ss or mm:ss format")
    parser.add_argument("--resolution", type=int, help="input resolution(small side) for depth model")
    parser.add_argument(
        "--limit-resolution",
        action="store_true",
        help=(
            "if the source resolution is lower than --resolution, "
            "the depth resolution will be limited to the source resolution."
        ),
    )
    parser.add_argument("--stereo-width", type=int, help="input width for row_flow_v3/row_flow_v2 model")
    parser.add_argument(
        "--ipd-offset", type=float, default=0, help="IPD Offset (width scale %%). 0-10 is reasonable value for Full SBS"
    )
    parser.add_argument(
        "--ema-normalize", action="store_true", help="use min/max moving average to normalize video depth"
    )
    parser.add_argument(
        "--ema-decay", type=float, default=0.75, help="parameter for ema-normalize (0-1). large value makes it smoother"
    )
    parser.add_argument("--ema-buffer", type=int, default=30, help="TODO")
    parser.add_argument(
        "--scene-detect",
        action="store_true",
        help=(
            "splitting a scene using shot boundary detection. "
            "ema and other states will be reset at the boundary of the scene"
        ),
    )
    parser.add_argument("--disable-scene-cache", action="store_true", help="disable --scene-detect cache")
    parser.add_argument("--scene-cache-file", type=str, help="force specify cache file for --scene-detect")
    parser.add_argument("--scene-cache-dir", type=str, help="specify cache directory for --scene-detect")
    parser.add_argument(
        "--scene-detect-only",
        action="store_true",
        help="run only --scene-detect and skip the subsequent video processing",
    )

    parser.add_argument(
        "--autocrop",
        type=str.upper,
        default=None,
        choices=["BLACK_TB", "BLACK", "FLAT_TB", "FLAT"],
        help=(
            "autocrop mode. automatically removes black bars. "
            "BLACK_TB: Removes only the top and bottom black bars. "
            "BLACK: Automatically removes black bars from all sides. "
            "FLAT_TB: Removes only the top and bottom flat-color borders."
            "FLAT: Removes flat-color borders. "
        ),
    )

    parser.add_argument(
        "--edge-dilation", type=int, nargs="+", default=[2, 1], help="loop count of edge dilation. <x> <y> or <xy>"
    )

    parser.add_argument(
        "--inpaint-model",
        type=str,
        default=None,
        choices=list(INPAINT_MODELS.keys()),
        help="inpaint model name defined in iw3/inpaint_models.yml",
    )
    parser.add_argument("--mask-inner-dilation", type=int, default=0, help="loop count of inner mask dilation")
    parser.add_argument("--mask-outer-dilation", type=int, default=0, help="loop count of outer mask dilation")
    parser.add_argument("--inpaint-max-width", type=int, default=None, help="max width of inpaint result")
    parser.add_argument(
        "--inpaint-overlap-frames",
        type=int,
        nargs="+",
        default=None,
        help="overlap/padding frames for video inpaint model. <frames> or <pre frames> <post frames>",
    )

    parser.add_argument(
        "--depth-aa", action="store_true", help="apply depth antialiasing. ignored for unsupported models"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=0,
        choices=[0, 1, 2, 3, 4, 8, 16],
        help="max inference worker threads for video processing. 0 is disabled",
    )
    parser.add_argument(
        "--video-format",
        "-vf",
        type=str,
        default="mp4",
        choices=["mp4", "mkv", "webm", "avi"],
        help="video container format",
    )
    parser.add_argument(
        "--format", "-f", type=str, default="png", choices=["png", "webp", "jpeg", "jxl"], help="output image format"
    )
    parser.add_argument(
        "--image-quality",
        type=int,
        default=None,
        help="output image quality (1-100) for jpeg/webp/jxl. 100 means lossless for webp/jxl. "
        "If not specified, jpeg uses 95 and webp/jxl are lossless",
    )
    parser.add_argument("--video-codec", "-vc", type=str, default=None, help="video codec")
    parser.add_argument(
        "--hwaccel", type=str, default=None, choices=VU.HW_DEVICES, help="hardware accelerator for the video decoder"
    )
    parser.add_argument(
        "--disable-software-fallback", action="store_true", help="disable software fallback for hardware hwaccel"
    )

    parser.add_argument(
        "--metadata", type=str, nargs="?", default=None, const="filename", choices=["filename"], help="Add metadata"
    )
    parser.add_argument(
        "--find-param",
        type=str,
        nargs="+",
        choices=["divergence", "convergence", "foreground-scale", "ipd-offset"],
        help="outputs results for various parameter combinations",
    )

    parser.add_argument(
        "--colorspace",
        type=str,
        default="auto",
        choices=[
            "unspecified",
            "auto",
            "bt709",
            "bt709-pc",
            "bt709-tv",
            "bt601",
            "bt601-pc",
            "bt601-tv",
            "bt2020-tv",
            "bt2020-pq-tv",
        ],
        help="video colorspace",
    )
    # Deprecated
    parser.add_argument("--zoed-batch-size", type=int, help="Deprecated. Use --batch-size instead")
    parser.add_argument("--zoed-height", type=int, help="Deprecated. Use --resolution instead")

    return parser


def calc_auto_warp_steps(method, divergence, synthetic_view):
    divergence = divergence if synthetic_view == "both" else divergence * 2
    if method == "row_flow_v2" and divergence > ROW_FLOW_V2_MAX_DIVERGENCE:
        return math.ceil(divergence / ROW_FLOW_V2_AUTO_STEP_DIVERGENCE)
    if method in {"row_flow", "row_flow_v3"} and divergence > ROW_FLOW_V3_MAX_DIVERGENCE:
        return math.ceil(divergence / ROW_FLOW_V3_AUTO_STEP_DIVERGENCE)

    return None


def set_state_args(args, stop_event=None, tqdm_fn=None, depth_model=None, suspend_event=None):
    if depth_model is None:
        depth_model = create_depth_model(args.depth_model)

    convergence_model = None
    if args.convergence_mode == "sod_v1":
        convergence_model = ConvergenceEstimator(args.convergence, device_id=args.gpu[0], compile=args.compile)

    if args.export_disparity:
        args.export = True
    if args.export_depth_only and not args.export:
        raise ValueError("--export-depth-only must be specified together with --export or --export-disparity")
    if args.export_depth_fit and not args.export:
        raise ValueError("--export-depth-fit must be specified together with --export or --export-disparity")

    if depth_model.get_name() == "VideoDepthAnything":
        if not args.ema_normalize:
            warnings.warn("--ema-normalize is highly recommended for VideoDepthAnything")
        if not args.scene_detect:
            warnings.warn("--scene-detect is highly recommended for VideoDepthAnything")

    if args.depth_aa and not is_depth_aa_supported(args.depth_model):
        warnings.warn(f"--depth-aa is not supported for `{args.depth_model}`. Ignored")

    if is_video(args.output):
        # replace --video-format when filename is specified
        ext = path.splitext(args.output)[-1]
        if ext == ".mp4":
            args.video_format = "mp4"
        elif ext == ".mkv":
            args.video_format = "mkv"
        elif ext == ".avi":
            args.video_format = "avi"
        elif ext == ".webm":
            args.video_format = "webm"

    args.video_extension = "." + args.video_format
    if args.video_codec is None:
        args.video_codec = VU.get_default_video_codec(args.video_format)

    if not args.profile_level or args.profile_level == "auto":
        args.profile_level = None

    # deprecated options
    if args.zoed_batch_size is not None:
        args.batch_size = args.zoed_batch_size
        warnings.warn("--zoed-batch-size is deprecated. Use --batch-size instead")
    if args.zoed_height is not None:
        args.resolution = args.zoed_height
        warnings.warn("--zoed-height is deprecated. Use --resolution instead")
    if args.remove_bg:
        warnings.warn("--remove-bg is deleted")

    args.state = {
        "stop_event": stop_event,
        "suspend_event": suspend_event,
        "tqdm_fn": tqdm_fn,
        "depth_model": depth_model,
        "convergence_model": convergence_model,
        "device": create_device(args.gpu),
        "devices": [create_device(gpu_id) for gpu_id in args.gpu],
    }

    gc_collect()

    return args


def export_main(args):
    if is_text(args.input):
        raise NotImplementedError("--export with text format input is not supported")

    depth_model = args.state["depth_model"]

    if path.isdir(args.input):
        if not is_output_dir(args.output):
            raise ValueError("-o must be a directory")
        if not args.recursive:
            if depth_model.is_image_supported():
                export_images(args.input, args.output, args)
                gc_collect()
            if depth_model.is_video_supported():
                for video_file in VU.list_videos(args.input):
                    if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
                        return args
                    export_video(video_file, args.output, args)
                    gc_collect()
        else:
            subdirs = list_subdir(args.input, include_root=True, excludes=args.output)
            for input_dir in subdirs:
                output_dir = path.normpath(path.join(args.output, path.relpath(input_dir, start=args.input)))
                if depth_model.is_image_supported():
                    export_images(input_dir, output_dir, args, title=path.relpath(input_dir, args.input))
                    gc_collect()
                if depth_model.is_video_supported():
                    for video_file in VU.list_videos(input_dir):
                        if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
                            return args
                        export_video(video_file, output_dir, args)
                        gc_collect()

    elif is_image(args.input):
        if not is_output_dir(args.output):
            raise ValueError("-o must be a directory")
        if not depth_model.is_image_supported():
            raise ValueError(f"{args.depth_model} does not support image input")
        export_images(args.input, args.output, args)
    elif is_video(args.input):
        if not is_output_dir(args.output):
            raise ValueError("-o must be a directory")
        if not depth_model.is_video_supported():
            raise ValueError(f"{args.depth_model} not support video input")
        export_video(args.input, args.output, args)
    else:
        raise ValueError("Unrecognized file type")


def is_yaml(filename):
    return path.splitext(filename)[-1].lower() in {".yaml", ".yml"}


def iw3_main(args):
    assert not (args.rotate_left and args.rotate_right)
    assert (
        sum(
            [
                1
                for flag in (
                    args.half_sbs,
                    args.vr180,
                    args.anaglyph,
                    args.tb,
                    args.half_tb,
                    args.cross_eyed,
                    args.half_rgbd,
                    args.rgbd,
                )
                if flag
            ]
        )
        < 2
    )

    if len(args.gpu) > 1 and len(args.gpu) > args.max_workers:
        # For GPU round-robin on thread pool
        args.max_workers = len(args.gpu)

    if args.warp_steps is None:
        args.warp_steps = calc_auto_warp_steps(
            method=args.method, divergence=args.divergence, synthetic_view=args.synthetic_view
        )

    if path.normpath(args.input) == path.normpath(args.output):
        raise ValueError("input and output must be different file")

    if args.image_quality is not None and not 1 <= args.image_quality <= 100:
        raise ValueError(f"--image-quality must be between 1 and 100: {args.image_quality}")

    if args.format == "jxl" or path.splitext(args.output)[-1].lower() == ".jxl":
        IL.ensure_jpeg_xl()

    if args.export and is_yaml(args.input):
        raise ValueError("YAML file input does not support --export")

    if args.tune and args.video_codec == "libx265":
        if len(args.tune) != 1:
            raise ValueError(f"libx265 does not support multiple --tune options.\ntune={','.join(args.tune)}")
        if args.tune[0] in {"film", "stillimage"}:
            raise ValueError(
                f"libx265 does not support --tune {args.tune[0]}\n"
                "available options: grain,animation,psnr,zerolatency,fastdecode"
            )

    assert args.state["depth_model"] is not None
    depth_model = args.state["depth_model"]
    if args.update:
        depth_model.force_update()

    if not is_yaml(args.input):
        if not depth_model.loaded():
            depth_model.load(
                gpu=args.gpu,
                resolution=args.resolution,
                limit_resolution=args.limit_resolution,
                stop_event=args.state["stop_event"],
                tqdm_fn=args.state["tqdm_fn"],
            )
            if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
                return args

        is_metric = depth_model.is_metric()
        args.mapper = resolve_mapper_name(
            mapper=args.mapper,
            foreground_scale=args.foreground_scale,
            metric_depth=is_metric,
            mapper_type=args.mapper_type,
        )
    else:
        depth_model = None
        # specified args.mapper never used in process_config_*
        args.mapper = "none"

    if args.export:
        export_main(args)
        return args

    if not (args.rgbd or args.half_rgbd):
        side_model = create_stereo_model(
            args.method,
            divergence=args.divergence * (2.0 if args.synthetic_view in {"right", "left"} else 1.0),
            device_id=args.gpu[0],
            inpaint_model=args.inpaint_model,
            overlap_frames=args.inpaint_overlap_frames,
        )
    else:
        side_model = None
    if (
        side_model is not None
        and len(args.gpu) > 1
        and args.method not in {"forward_inpaint", "mlbw_l2_inpaint", "monobw_inpaint"}
    ):
        side_model = DeviceSwitchInference(side_model, device_ids=args.gpu)

    if args.find_param:
        assert is_image(args.input) and (path.isdir(args.output) or not path.exists(args.output))
        find_param(args, depth_model, side_model)
        return args

    if path.isdir(args.input):
        if not is_output_dir(args.output):
            raise ValueError("-o must be a directory")
        if args.scene_cache_file is not None:
            raise ValueError("--scene-cache-file cannot be used in batch processing. Use --scene-cache-dir instead.")

        if not args.recursive:
            if depth_model.is_image_supported():
                image_files = ImageLoader.listdir(args.input)
                process_images(image_files, args.output, args, depth_model, side_model, title="Images")
                gc_collect()
            if depth_model.is_video_supported():
                for video_file in VU.list_videos(args.input):
                    if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
                        return args
                    try:
                        process_video(video_file, args.output, args, depth_model, side_model)
                    except KeyboardInterrupt:
                        raise
                    except:  # noqa
                        if not args.skip_error:
                            print(f"Error: {video_file}", file=sys.stderr)
                            raise
                        print_exception(video_file)
                    gc_collect()
        else:
            subdirs = list_subdir(args.input, include_root=True, excludes=args.output)
            for input_dir in subdirs:
                output_dir = path.normpath(path.join(args.output, path.relpath(input_dir, start=args.input)))
                if depth_model.is_image_supported():
                    image_files = ImageLoader.listdir(input_dir)
                    if image_files:
                        process_images(
                            image_files,
                            output_dir,
                            args,
                            depth_model,
                            side_model,
                            title=path.relpath(input_dir, args.input),
                        )
                        gc_collect()
                if depth_model.is_video_supported():
                    for video_file in VU.list_videos(input_dir):
                        if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
                            return args
                        try:
                            process_video(video_file, output_dir, args, depth_model, side_model)
                        except KeyboardInterrupt:
                            raise
                        except:  # noqa
                            if not args.skip_error:
                                print(f"Error: {video_file}", file=sys.stderr)
                                raise
                            print_exception(video_file)
                        gc_collect()

    elif is_yaml(args.input):
        config = export_config.ExportConfig.load(args.input)
        if config.type == export_config.VIDEO_TYPE:
            process_config_video(config, args, side_model)
        if config.type == export_config.IMAGE_TYPE:
            process_config_images(config, args, side_model)
    elif is_text(args.input):
        if not is_output_dir(args.output):
            raise ValueError("-o must be a directory")
        if args.scene_cache_file is not None:
            raise ValueError("--scene-cache-file cannot be used in batch processing. Use --scene-cache-dir instead.")

        files = []
        with open(args.input, mode="r", encoding="utf-8") as f:
            for line in f.readlines():
                line = line.strip()
                if not line.startswith("#"):
                    files.append(line.strip())
        if depth_model.is_image_supported():
            image_files = [f for f in files if is_image(f)]
            process_images(image_files, args.output, args, depth_model, side_model, title="Images")
        if depth_model.is_video_supported():
            video_files = [f for f in files if is_video(f)]
            for video_file in video_files:
                if args.state["stop_event"] is not None and args.state["stop_event"].is_set():
                    return args
                process_video(video_file, args.output, args, depth_model, side_model)
                gc_collect()
    elif is_video(args.input):
        if not depth_model.is_video_supported():
            raise ValueError(f"{args.depth_model} does not support video input")
        process_video(args.input, args.output, args, depth_model, side_model)
    elif is_image(args.input):
        if not depth_model.is_image_supported():
            raise ValueError(f"{args.depth_model} does not support image input")
        depth_model.disable_ema()
        if side_model is not None and hasattr(side_model, "set_mode"):
            side_model.set_mode("image")
            side_model.reset()
        if args.state["convergence_model"] is not None:
            args.state["convergence_model"].reset(enable_ema=False)

        if is_output_dir(args.output):
            os.makedirs(args.output, exist_ok=True)
            output_filename = path.join(args.output, make_output_filename(args.input, args, video=False))
            output_format = args.format
        else:
            output_filename = args.output
            output_format = resolve_image_format(output_filename, default_format=args.format)

        rgb, alpha = load_image_rgb_alpha(
            args.input, device=args.state["device"], exif_transpose=not args.disable_exif_transpose
        )
        output = process_image(rgb, args, depth_model, side_model, alpha=alpha)
        make_parent_dir(output_filename)
        save_tensor_image(output, output_filename, format=output_format, quality=args.image_quality)
    else:
        raise ValueError("Unrecognized file type")

    return args


def find_param(args, depth_model, side_model):
    im, _ = load_image_simple(args.input, color="rgb")
    if im is None:
        raise RuntimeError(f"{args.input} cannot be loadded")
    im = TF.to_tensor(im).to(args.state["device"])

    args.metadata = "filename"
    os.makedirs(args.output, exist_ok=True)
    if args.method == "forward_fill":
        divergence_cond = range(1, 10 + 1) if "divergence" in args.find_param else [args.divergence]
        convergence_cond = np.arange(-2, 2, 0.25) if "convergence" in args.find_param else [args.convergence]
    else:
        max_divegence = 10 if args.method.startswith("mlbw_") else 5
        divergence_cond = range(1, max_divegence + 1) if "divergence" in args.find_param else [args.divergence]
        convergence_cond = np.arange(0, 1, 0.25) if "convergence" in args.find_param else [args.convergence]

    foreground_scale_cond = range(0, 3 + 1) if "foreground-scale" in args.find_param else [args.foreground_scale]
    ipd_offset_cond = range(0, 5 + 1) if "ipd-offset" in args.find_param else [args.ipd_offset]
    is_metric = depth_model.is_metric()

    params = []
    for divergence in divergence_cond:
        for convergence in convergence_cond:
            for foreground_scale in foreground_scale_cond:
                for ipd_offset in ipd_offset_cond:
                    params.append((divergence, convergence, foreground_scale, ipd_offset))

    for divergence, convergence, foreground_scale, ipd_offset in tqdm(params, ncols=80):
        args.divergence = float(divergence)
        args.convergence = float(convergence)
        args.ipd_offset = ipd_offset
        args.foreground_scale = foreground_scale
        args.mapper = resolve_mapper_name(
            mapper=None, foreground_scale=args.foreground_scale, metric_depth=is_metric, mapper_type=args.mapper_type
        )

        output_filename = path.join(args.output, make_output_filename("param.png", args, video=False))
        output = process_image(im, args, depth_model, side_model)
        output = to_pil_image(output)
        output.save(output_filename)
