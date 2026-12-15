## 1. Install dependencies packages

```
sudo apt-get install git-core libmagickwand-dev libraqm-dev python3-dev
```

## 2. Clone

```
git clone https://github.com/nagadomi/nunif.git
cd nunif
```

If you want to use the `dev` branch, execute the following command.
```
git clone https://github.com/nagadomi/nunif.git -b dev
```
or
```
git fetch --all
git checkout -b dev origin/dev
```

## 3. Setup virtualenv (optional)

initialize
```
python3 -m venv .venv
```

activate
```
source .venv/bin/activate
```

## 4. Install Pytorch and pip packages

### Pytorch

If you are using an NVIDIA GPU, 
```
pip3 install -r requirements-torch.txt
```
or if you are using an AMD GPU.
```
pip3 install -r requirements-torch-rocm.txt
```

### Pip packages
```
pip3 install -r requirements.txt
```

### GUI (optional)
If you want to use GUI, install wxpython >= 4.0.0, < 4.4.0
```
sudo apt-get install python3-wxgtk4.0
```
or install wheel package from https://extras.wxpython.org/wxPython4/extras/linux/gtk3/ .
```
pip install -f https://extras.wxpython.org/wxPython4/extras/linux/gtk3/ubuntu-22.04/ "wxpython>=4.0.0,<4.4.0"
```
or build from source. See [Prerequisites](https://github.com/wxWidgets/Phoenix#prerequisites) first.
```
sudo apt-get install libgtk-3-dev
pip3 install -r requirements-gui.txt
```

#### iw3-desktop on Wayland (optional)

To capture the screen on a **Wayland** session in [iw3-desktop](iw3/docs/desktop.md), install either:

*   `obs` backend (GNOME, KDE, etc. via Desktop Portal / PipeWire):
    ```
    sudo apt-get install obs-plugins
    ```
*   `kwcapture` backend (KDE Plasma only):
    ```
    pip3 install kwcapture
    ```

If you want to use training code, install `requirements-dev.txt`.

```
pip3 install -r requirements-dev.txt
```

For instructions on how to build PyAV from source, please refer to [Building PyAV from source](#building-pyav-from-source).

## 5. Download pre-trained models

### waifu2x

```
python3 -m waifu2x.download_models
python3 -m waifu2x.web.webgen
```

See also [waifu2x README.md](waifu2x/README.md)

### iw3

Sync torch.hub repositories (pre-trained models are downloaded automatically on first use):

```
python -m iw3.update_hub
```

See also [iw3 README.md](iw3/README.md).


### Building PyAV from source

Since NVENC is included in the binary package from PyAV 14.2.0, there is no need to build from source if you just want to use NVENC.

If you want to use the LGPL version of ffmpeg or codecs that are not included in PyAV, you can build PyAV from source to link it with your local ffmpeg.

PyAV supports different FFmpeg versions depending on the PyAV version.

- `av==19.0.2` works with FFmpeg 9.0.x or 8.1.x.

When using local ffmpeg packages:
```
sudo apt-get install ffmpeg libavcodec-dev libavformat-dev libavdevice-dev libavutil-dev libavfilter-dev libswscale-dev libswresample-dev
pip install --force-reinstall git+https://github.com/PyAV-Org/PyAV.git@v19.0.2
```

If you want to specify the path to ffmpeg, you can specify it with `PKG_CONFIG_LIBDIR` (for example, `~/opt/ffmpeg/`):
```
PKG_CONFIG_LIBDIR=~/opt/ffmpeg/lib/pkgconfig pip install --force-reinstall git+https://github.com/PyAV-Org/PyAV.git@v19.0.2
```
Note that in this case, setting `LD_LIBRARY_PATH` is required at runtime.
```
export LD_LIBRARY_PATH=~/opt/ffmpeg/lib:$LD_LIBRARY_PATH
# if needed
# export PATH=~/opt/ffmpeg/bin:$PATH
```

Binary builds of ffmpeg with various configurations and versions are available from https://github.com/BtbN/FFmpeg-Builds/releases .
(The `*-shared` version is required to build. Use `GPL, shared` or `LGPL, shared`.)
