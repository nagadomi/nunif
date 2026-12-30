# Waifu2x

waifu2x: Image Super-Resolution for Anime-Style Art. Also it supports photo models (GAN based models)

[日本語の説明](docs/gui_ja.md)

## Setup

First see the [installation section](../README.md#install).

Download pre-trained models.
```
python -m waifu2x.download_models
```
This command downloads the pre-trained models to `waifu2x/pretrained_models`.

# Current limitations

The CLI allows you to switch the image library to be used with `--image-lib (pil|wand)`. When `--image-lib pil`(default), 16bit image output is not supported. If you want to use `--depth 16`, specify `--image-lib wand`.

When `--format jpeg` is specified, the transparent areas of the image will be set to white background and the alpha channel will be removed.

When `--format jpeg` or `--format webp` is specified, image-gamma value(gAMA) is ignored (removed from the output image).

JPEG XL (`.jxl`) input and `--format jxl` output are supported via `pylibjxl` (included in `requirements.txt`). If `pylibjxl` is not installed, `pillow-jxl-plugin` is used as a fallback when available.

`--image-quality` (1-100) sets the output quality for `jpeg`/`webp`/`jxl`; 100 means lossless for `webp`/`jxl`. If not specified, `jpeg` uses quality 95 and `webp`/`jxl` are lossless. The GUI has an equivalent Quality control (default 100).

# Note for ubuntu image viewer

In Ubuntu 22.04, gThumb(default image viewer) has a bug in rendering webp's alpha channel. If you encounter any problems with the alpha channel, please check it with google-chrome.

# Note for update

`waifu2x/pretrained_models` is not automatically updated.
If new `pretrained_models` are available, run `python -m waifu2x.download_models` manually after updating the sourcecode.

# Graphical User Interface

See [waifu2x GUI](docs/gui.md).

# Command Line Interface

See [waifu2x Command Line Interface](docs/cli.md).

# Web Application (server)

See [waifu2x Web Application](docs/web.md)

# Web Application (in-browser)

See [unlimited:waifu2x](unlimited_waifu2x/README.md)

# Python API (torch.hub)

See [Python API](docs/python_api.md)

# Training

See [waifu2x Model Training](docs/training.md)
