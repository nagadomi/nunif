import base64
import io
import math
import struct

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageCms, ImageOps, PngImagePlugin, UnidentifiedImageError

from ..logger import logger
from ..transforms.functional import quantize256

try:
    import pylibjxl

    pylibjxl.register_pillow()
    JPEG_XL_AVAILABLE = True
    JPEG_XL_BACKEND = "pylibjxl"
except ImportError:
    try:
        import pillow_jxl  # noqa: F401

        JPEG_XL_AVAILABLE = True
        JPEG_XL_BACKEND = "pillow_jxl"
    except ImportError:
        JPEG_XL_AVAILABLE = False
        JPEG_XL_BACKEND = None


def ensure_jpeg_xl():
    if not JPEG_XL_AVAILABLE:
        raise RuntimeError("JPEG XL support requires pylibjxl. Install it with `pip install pylibjxl`.")


sRGB_profile = ImageCms.createProfile("sRGB")
CIE_Gray_profile = ImageCms.ImageCmsProfile(
    io.BytesIO(
        base64.b64decode("""
AAABqE95cmECMAAAbW50ckdSQVlMYWIgB9oACQABABUADAASYWNzcCpuaXg3FKy3bm9uZW5vbmX+
/v7/ZG1ubwAAAAAAAPbWAAEAAAAA0y1veXJhAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAFY3BydAAAAMAAAABFZGVzYwAAAQgAAABld3RwdAAAAXAAAAAUYmtw
dAAAAYQAAAAUa1RSQwAAAZgAAAAQdGV4dAAAAABDb3B5cmlnaHQgKEMpIDIwMDUtMjAxMCBLYWkt
VXdlIEJlaHJtYW5uIDx3d3cuYmVocm1hbm4ubmFtZT4AAAAAZGVzYwAAAAAAAAALR3JheSBDSUUq
TAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABYWVogAAAAAAAA9tYAAQAAAADTLVhZWiAAAAAAAAAA
AAAAAAAAAAAAY3VydgAAAAAAAAABAQAAAA==
""")
    )
)  # from debian/icc-profiles-free/Gray-CIE_L.icc
GAMMA_LCD = 45454


def remove_alpha(im, bg_color=255):
    bg_color = tuple([bg_color] * (len(im.mode) - 1))
    nobg = Image.new(im.mode[:-1], im.size, bg_color)
    nobg.paste(im, im.getchannel("A"))
    return nobg


def convert_i2l(im):
    # https://github.com/python-pillow/Pillow/issues/5991
    return im.point(lambda i: i / 255).convert("L")


def _load_image(im, filename, color=None, keep_alpha=False, bg_color=255, exif_transpose=False):
    meta = {"engine": "pil", "filename": filename}
    im.load()
    if exif_transpose:
        ImageOps.exif_transpose(im, in_place=True)

    meta["mode"] = im.mode

    if im.mode in {"L", "I", "RGB", "P"}:
        transparency = im.info.get("transparency")
        if isinstance(transparency, bytes) or isinstance(transparency, int):
            if im.mode in {"RGB", "P"}:
                im = im.convert("RGBA")
            elif im.mode == "L":
                im = im.convert("LA")
    meta["icc_profile"] = im.info.get("icc_profile")
    if meta["icc_profile"] is not None:
        with io.BytesIO(meta["icc_profile"]) as io_handle:
            # TODO: I'm not sure
            src_profile = ImageCms.ImageCmsProfile(io_handle)
            try:
                if im.mode == "CMYK":
                    im = ImageCms.profileToProfile(im, src_profile, sRGB_profile, outputMode="RGB")
                elif im.mode == "L":
                    im = ImageCms.profileToProfile(im, src_profile, CIE_Gray_profile, outputMode="L")
                elif im.mode == "LA":
                    alpha = im.getchannel("A")
                    im = im.convert("L")
                    try:
                        im = ImageCms.profileToProfile(im, src_profile, CIE_Gray_profile, outputMode="L")
                    finally:
                        im.putalpha(alpha)
                else:
                    im = ImageCms.profileToProfile(im, src_profile, sRGB_profile)
            except ImageCms.PyCMSError as e:
                logger.warning(f"pil_io.load_image: profile error: im.mode={im.mode}, {e}")

    if im.mode not in {"RGB", "RGBA", "L", "LA"}:
        if im.mode in {"I", "I;16"}:
            # convert in to_tensor
            pass
        else:
            im = im.convert("RGB")

    meta["depth"] = 8 if im.mode not in {"I", "I;16"} else 16
    meta["grayscale"] = im.mode in {"L", "LA", "I", "I;16"}
    meta["gamma"] = None
    gamma = im.info.get("gamma")
    if gamma is not None:
        if not isinstance(gamma, float):
            gamma = float(gamma)
        if math.isfinite(gamma) and 0 < gamma < 10000:
            gamma_int = int(gamma * 100000)
            if gamma_int != 0 and gamma_int != GAMMA_LCD:
                meta["gamma"] = gamma_int

    if color is None:
        if im.mode in {"RGB", "RGBA"}:
            color = "rgb"
        else:
            color = "gray"

    if im.mode not in {"I", "I;16"}:
        if color == "rgb":
            if keep_alpha:
                if im.mode == "L":
                    im = im.convert("RGB")
                elif im.mode == "LA":
                    im = im.convert("RGBA")
            else:
                if im.mode in {"LA", "RGBA"}:
                    im = remove_alpha(im, bg_color=bg_color)
                if im.mode != "RGB":
                    im = im.convert("RGB")
        elif color == "gray":
            if keep_alpha:
                if im.mode == "RGB":
                    im = im.convert("L")
                elif im.mode == "RGBA":
                    im = im.convert("LA")
            else:
                if im.mode in {"LA", "RGBA"}:
                    im = remove_alpha(im, bg_color=bg_color)
                if im.mode != "L":
                    im = im.convert("L")

    return im, meta


def _load_image_simple(filename, color="rgb", bg_color=255, exif_transpose=False):
    im = Image.open(filename)
    im.load()
    if exif_transpose:
        ImageOps.exif_transpose(im, in_place=True)

    transparency = im.info.get("transparency")
    if isinstance(transparency, bytes) or isinstance(transparency, int):
        if im.mode in {"RGB", "P"}:
            im = im.convert("RGBA")
        elif im.mode == "L":
            im = im.convert("LA")
    if im.mode in {"LA", "RGBA"}:
        im = remove_alpha(im, bg_color=bg_color)

    if color == "rgb" and im.mode != "RGB":
        if im.mode in {"I", "I;16"}:
            im = convert_i2l(im)
        im = im.convert("RGB")
    elif color == "gray" and im.mode != "L":
        if im.mode in {"I", "I;16"}:
            im = convert_i2l(im)
        else:
            im = im.convert("L")
    return im, {"filename": filename}


def load_image_simple(filename, color="rgb", bg_color=255, exif_transpose=False, **kwargs):
    try:
        im, meta = _load_image_simple(filename, color=color, bg_color=bg_color, exif_transpose=exif_transpose)
        return im, meta
    except UnidentifiedImageError:
        return None, None
    except Image.DecompressionBombError:
        return None, None
    except OSError:
        return None, None
    except ValueError:
        # Decompressed Data Too Large
        return None, None
    except SyntaxError:
        # SyntaxError: broken PNG file
        return None, None


def load_image(filename, color=None, keep_alpha=False, bg_color=255, exif_transpose=False, **kwargs):
    assert color is None or color in {"rgb", "gray"}
    with open(filename, "rb") as f:
        try:
            im = Image.open(f)
            return _load_image(
                im, filename, color=color, keep_alpha=keep_alpha, bg_color=bg_color, exif_transpose=exif_transpose
            )
        except UnidentifiedImageError:
            return None, None
        except Image.DecompressionBombError:
            return None, None
        except OSError:
            return None, None
        except ValueError:
            # Decompressed Data Too Large
            return None, None
        except SyntaxError:
            # SyntaxError: broken PNG file
            return None, None


def decode_image(buff, filename=None, color=None, keep_alpha=False, bg_color=255, exif_transpose=False, **kwargs):
    with io.BytesIO(buff) as data:
        try:
            im = Image.open(data)
            return _load_image(
                im, filename, color=color, keep_alpha=keep_alpha, bg_color=bg_color, exif_transpose=exif_transpose
            )
        except UnidentifiedImageError:
            return None, None
        except Image.DecompressionBombError:
            return None, None
        except OSError:
            return None, None
        except ValueError:
            return None, None
        except SyntaxError:
            return None, None


def encode_image(im, format="png", meta=None, bg_color=255, quality: int | None = None, **save_options):
    with io.BytesIO() as fp:
        save_image(im, fp, meta=meta, bg_color=bg_color, format=format, quality=quality, **save_options)
        return fp.getvalue()


def to_tensor(im, return_alpha=False, device="cpu"):
    alpha = None
    if im.mode == "RGBA":
        alpha = im.getchannel("A")
        im = im.convert("RGB")
    elif im.mode == "LA":
        alpha = im.getchannel("A")
        im = im.convert("L")

    x = TF.pil_to_tensor(im).to(device)
    if x.dtype != torch.float32:
        x = x.float() / torch.iinfo(x.dtype).max

    if return_alpha:
        if alpha is not None:
            alpha = TF.pil_to_tensor(alpha).to(device)
            if alpha.dtype != torch.float32:
                alpha = alpha.float() / torch.iinfo(alpha.dtype).max
        return x, alpha
    return x


def to_image(im, alpha=None, depth=None):
    if depth == 16:
        # PIL does not support 16bit RGB so this case is 16bit grayscale
        if im.shape[0] != 1:
            im = im.mean(dim=0, keepdim=True)
        im = im * 0xFFFF
        im = im.to(torch.int16).cpu().numpy().astype(np.uint16)[0]
        im = Image.fromarray(im)
        if alpha is not None:
            alpha = Image.fromarray(quantize256(alpha).squeeze(0).contiguous().cpu().numpy())
            im.putalpha(alpha)
    else:
        if alpha is not None and im.shape[0] in {1, 3}:
            im = torch.cat((im, alpha.to(im.device)), dim=0)
            alpha = None
        im = quantize256(im)
        if im.shape[0] == 1:
            im = im.squeeze(0).contiguous().cpu().numpy()
        else:
            im = im.permute(1, 2, 0).contiguous().cpu().numpy()
        im = Image.fromarray(im)
        if alpha is not None:
            alpha = Image.fromarray(quantize256(alpha).squeeze(0).contiguous().cpu().numpy())
            im.putalpha(alpha)
    return im


def save_image(im, filename, format="png", meta=None, bg_color=255, quality: int | None = None, **save_options):
    # quality: 1-100 for jpeg/webp/jxl. 100 means lossless for webp/jxl.
    # None keeps the legacy defaults (jpeg quality 95, webp/jxl lossless).
    if quality is not None and not 1 <= quality <= 100:
        raise ValueError(f"quality must be between 1 and 100: {quality}")
    icc_profile = None
    if meta is not None:
        assert meta["engine"] == "pil"

        if meta["icc_profile"] is not None:
            with io.BytesIO(meta["icc_profile"]) as io_handle:
                # TODO: I'm not sure
                dst_profile = ImageCms.ImageCmsProfile(io_handle)
                try:
                    if meta["mode"] == "CMYK":
                        im = ImageCms.profileToProfile(im, sRGB_profile, dst_profile, outputMode="CMYK")
                        im = im.convert("RGB")
                    elif meta["mode"] == "L":
                        im = im.convert("L")
                        im = ImageCms.profileToProfile(im, CIE_Gray_profile, dst_profile, outputMode="L")
                    elif meta["mode"] == "LA":
                        alpha = im.getchannel("A")
                        im = im.convert("L")
                        try:
                            im = ImageCms.profileToProfile(im, CIE_Gray_profile, dst_profile, outputMode="L")
                        finally:
                            im.putalpha(alpha)
                    else:
                        im = ImageCms.profileToProfile(im, sRGB_profile, dst_profile)
                    icc_profile = meta["icc_profile"]
                except ImageCms.PyCMSError as e:
                    logger.warning(
                        f"pil_io.save_image: profile error: im.mode={im.mode}, meta[mode]={meta['mode']}, {e}"
                    )

        if meta["grayscale"]:
            if im.mode == "RGB":
                im = im.convert("L")
            elif im.mode == "RGBA":
                im = im.convert("LA")

    if format == "png":
        pnginfo = PngImagePlugin.PngInfo()
        if meta is not None and meta["gamma"] is not None:
            pnginfo.add(b"gAMA", struct.pack(">I", meta["gamma"]))
        options = {
            "icc_profile": icc_profile,
            "pnginfo": pnginfo,
            "compress_level": 6,
        }
    elif format == "webp":
        # TODO: gamma
        if quality is None or quality >= 100:
            options = {"icc_profile": icc_profile, "quality": 20, "method": 4, "lossless": True}
        else:
            options = {"icc_profile": icc_profile, "quality": quality, "method": 4, "lossless": False}
        if im.mode in {"I", "I;16"}:
            # webp does not support 16bit grayscale
            im = convert_i2l(im)

    elif format in {"jpg", "jpeg"}:
        format = "jpeg"  # fix format name
        options = {
            "icc_profile": icc_profile,
            "quality": 95 if quality is None else quality,
            "subsampling": "4:4:4",
        }
        if im.mode in {"LA", "RGBA"}:
            im = remove_alpha(im, bg_color=bg_color)
            fn = filename if isinstance(filename, str) else "(ByteIO)"
            logger.warning(f"pil_io.save_image: {fn}: alpha channel is removed")

        if im.mode in {"I", "I;16"}:
            # jpeg does not support 16bit grayscale
            im = convert_i2l(im)
    elif format == "jxl":
        ensure_jpeg_xl()
        if JPEG_XL_BACKEND == "pylibjxl" and im.mode in {"I", "I;16"}:
            # pylibjxl only writes 8bit JXL
            im = convert_i2l(im)
        # TODO: gamma
        if quality is None or quality >= 100:
            options = {"icc_profile": icc_profile, "lossless": True}
        else:
            options = {"icc_profile": icc_profile, "quality": quality, "lossless": False}
    else:
        raise NotImplementedError(format)

    options.update(save_options)
    im.save(filename, format=format, **options)


try:
    import cv2

    def to_cv2(im):
        cvim = np.array(im, dtype=np.uint8)
        if cvim.ndim == 2:
            # grayscale
            pass
        elif cvim.shape[2] == 3:
            # RGB
            cvim = cv2.cvtColor(cvim, cv2.COLOR_RGB2BGR)
        elif cvim.shape[2] == 4:
            # RGBA
            cvim = cv2.cvtColor(cvim, cv2.COLOR_RGBA2BGRA)
        return cvim

    def cv2_to_pil(cvim):
        cvim = cv2.cvtColor(cvim, cv2.COLOR_BGR2RGB)
        return Image.fromarray(cvim)

except ModuleNotFoundError:

    def to_cv2(im):
        raise NotImplementedError("opencv-python is not installed")
