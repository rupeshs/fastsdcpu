<div align="center">

# FastSD CPU

**Fast Stable Diffusion image generation and editing on CPU, Intel GPU and NPU**

[![Release](https://img.shields.io/github/v/release/rupeshs/fastsdcpu?include_prereleases)](https://github.com/rupeshs/fastsdcpu/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Mentioned in Awesome OpenVINO](https://awesome.re/mentioned-badge-flat.svg)](https://github.com/openvinotoolkit/awesome-openvino)

<a href="https://trendshift.io/repositories/3957" target="_blank"><img src="https://trendshift.io/api/badge/repositories/3957" alt="rupeshs%2Ffastsdcpu | Trendshift" width="250" height="55"/></a>

[Installation](#installation) • [Usage](#usage) • [Documentation](#documentation) • [Changelog](docs/changelog.md)

</div>

FastSD CPU is a faster version of Stable Diffusion on CPU. It is based on [Latent Consistency Models](https://github.com/luosiallen/latent-consistency-model), [Adversarial Diffusion Distillation](https://nolowiz.com/fast-stable-diffusion-on-cpu-using-fastsd-cpu-and-openvino/) and other distilled models that generate images in a few steps.

With OpenVINO and SDXS-512-0.9, it creates a 512 x 512 image in **0.82 seconds** on a Core i7-12700.

![FastSD CPU Web UI](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastsdcpu-webui.png)

## Table of contents

- [News](#news)
- [Features](#features)
- [Performance](#performance)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Documentation](#documentation)
- [Architecture](#architecture)
- [Contributors](#contributors)
- [License](#license)
- [Disclaimer](#disclaimer)

## News

- **2026-12-12** - Qwen-Image 2.1 DMD2 (2 steps) support and image editing with multiple input images
- **2026-10-31** - Fibo 2.0 Edit Turbo support (OpenVINO, int4), instruction based image editing in 4 steps
- **2026-10-25** - FLUX.3 Image Klein support (OpenVINO, int4), text to image and image editing in 2 to 4 steps
- **2026-10-18** - Iris 3B Turbo support (OpenVINO), pixel-space image generation without a VAE
- **2026-07-05** - Bonsai image (1 bit) and FLUX.2 Klein GGUF support

See the [changelog](docs/changelog.md) for older news.

## Features

- **Fast inference** - 1 to 4 step image generation with SD Turbo, SDXL Turbo, SDXS, Hyper-SD, SDXL Lightning, LCM and FLUX models
- **Image generation** - text to image, image to image, image variations and [real-time text to image](#real-time-text-to-image)
- **[Image editing](docs/image-editing.md)** - instruction based editing with one or more input images, photo restoration and colorization
- **Three backends** - PyTorch, [OpenVINO](docs/openvino.md) and [GGUF](docs/gguf.md)
- **Intel AI PC support** - runs on the [CPU, GPU and NPU](docs/ai-pc.md)
- **Extensions** - [LoRA](docs/models.md#useloramodels), [ControlNet](docs/models.md#usecontrolnet), Tiny AutoEncoder and upscalers
- **Interfaces** - Web UI, desktop GUI (Qt) and command line
- **[Integrations](docs/integrations.md)** - REST API, MCP server, Open WebUI, ComfyUI and GIMP

See the [full list of features](docs/features.md).

## Performance

Tested on an Intel Core i7-12700 with OpenVINO and the Tiny AutoEncoder.

| Model          | Image size | Steps | Latency    |
| -------------- | ---------- | ----- | ---------- |
| SDXS-512-0.9   | 512 x 512  | 1     | **0.82 s** |
| SD Turbo       | 512 x 512  | 1     | 1.7 s      |
| SDXL Turbo     | 512 x 512  | 1     | 2.5 s      |
| Hyper-SD SDXL  | 768 x 768  | 1     | 6.3 s      |
| SDXL Lightning | 768 x 768  | 2     | 10 s       |

See [Benchmarks](docs/benchmarks.md) for the PyTorch results and the benchmark scripts.

## Requirements

<a id="supported-platforms"></a>

### Supported platforms

Windows, Linux, macOS, Android (Termux) and Raspberry Pi 4.

<a id="dependencies"></a>

### Dependencies

- Python 3.10 or higher
- [uv](https://docs.astral.sh/uv/getting-started/installation/), a fast Python package and project manager

The install scripts use uv to create a Python 3.11 environment in the `env` folder.

### Memory requirements

| Mode     | Model                          | Image size  | System RAM   |
| -------- | ------------------------------ | ----------- | ------------ |
| LCM      | SD Turbo, 1 step               | 512 x 512   | 2 GB         |
| LCM-LoRA | Dreamshaper v8, 3 steps        | 512 x 512   | 4 GB         |
| OpenVINO | FLUX.2 Klein 4B                | 512 x 512   | 8 GB         |
| OpenVINO | FLUX.3 Image Klein             | 512 x 512   | 8 to 9 GB    |
| OpenVINO | Iris 3B Turbo                  | 1024 x 1024 | 8.4 GB       |
| OpenVINO | Qwen-Image 2.1 DMD2            | 512 x 512   | 21 to 22 GB  |
| OpenVINO | FLUX.1 schnell                 | 512 x 512   | Around 30 GB |

For the models that support it, the Tiny AutoEncoder saves about 2 GB of memory. A guidance scale above 1.0 uses more memory and makes generation slower.

## Installation

First install the [dependencies](#dependencies). Then download the latest [release](https://github.com/rupeshs/fastsdcpu/releases), or clone this repository:

```bash
git clone https://github.com/rupeshs/fastsdcpu.git
cd fastsdcpu
```

### Windows

Double-click `install.bat`. The installation can take some time, depending on your internet speed.

### Linux

```bash
chmod +x install.sh
./install.sh
```

### macOS

```bash
chmod +x install-mac.sh
./install-mac.sh
```

> [!NOTE]
> OpenVINO is not supported on Macs with Apple silicon (M1, M2 and M3), but it works on Intel Macs. For faster image generation on Apple silicon, run `export DEVICE=mps` before you start the app.

<a id="dockersupport"></a>

### Docker

```bash
docker compose up
```

Then open <http://localhost:7860> in your browser.

<a id="android"></a>

### Android (Termux + PRoot)

Follow the [step by step guide](https://nolowiz.com/how-to-install-and-run-fastsd-cpu-on-android-temux-step-by-step-guide/) to install FastSD CPU on Android. See it [running on a Google Pixel 7 Pro](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastsdcpu-android-termux-pixel7.png).

<a id="raspberry"></a>

### Raspberry Pi 4

FastSD CPU works on a Raspberry Pi 4 with 4 GB RAM and 8 GB of swap memory. Use the [Linux](#linux) steps to install it.

### Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1SuAqskB-_gjWLYNRFENAkIXZ1aoyINqL?usp=sharing)

The notebook uses a GPU, because CPU and OpenVINO are limited in Colab.

## Usage

| Interface                          | Windows              | Linux and macOS       |
| ---------------------------------- | -------------------- | --------------------- |
| Web UI (all features)              | `start-webui.bat`    | `./start-webui.sh`    |
| Desktop GUI (basic features)       | `start.bat`          | `./start.sh`          |
| Real-time text to image            | `start-realtime.bat` | `./start-realtime.sh` |
| [REST API](docs/integrations.md#apisupport) server | `start-webserver.bat` | `./start-webserver.sh` |
| [MCP server](docs/integrations.md#mcpsupport) | `start-mcpserver.bat` | `./start-mcpserver.sh` |

On Linux and macOS, run `chmod +x start-*.sh` once before you use the real-time, REST API or MCP server scripts.

<details>
<summary>Desktop GUI screenshots</summary>

**Windows**

![FastSD CPU desktop GUI on Windows](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastsdcpu-gui.jpg)

**macOS**

![FastSD CPU desktop GUI on macOS](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastsdcpu-mac-gui.jpg)

</details>

### Command line

Activate the virtual environment in the `fastsdcpu` folder:

```bash
# Windows (Command Prompt)
env\Scripts\activate.bat

# Linux and macOS
source env/bin/activate
```

Generate an image:

```bash
python src/app.py --prompt "a cute cat" --use_openvino --inference_steps 1
```

To see all the options, run `python src/app.py -h`.

<details>
<summary>Command line screenshot</summary>

![FastSD CPU command line](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastcpu-cli.png)

</details>

<a id="real-time-text-to-image"></a>

### Real-time text to image (experimental)

FastSD CPU can generate images in near real time while you type, using OpenVINO on the CPU. Run the real-time start script and open the link in your browser. A 512 x 512 image takes about 0.82 seconds on an Intel Core i7.

[Watch the demo on YouTube](https://www.youtube.com/watch?v=0XMiLc_vsyI)

## Documentation

### Models and image generation

| Topic | Description |
| ----- | ----------- |
| <a id="models"></a>[Models](docs/models.md) | Configure LCM, OpenVINO and LCM-LoRA models |
| <a id="how-to-use-lcm-lora-models-offline"></a>[Offline LCM-LoRA](docs/models.md#use-lcm-lora-models-offline) | Load LCM-LoRA models from a local folder |
| <a id="openvino"></a><a id="iris-openvino"></a><a id="flux3-openvino"></a><a id="fibo2-openvino"></a><a id="qwen-image-openvino"></a>[OpenVINO](docs/openvino.md) | Default OpenVINO models, model notes and converting your own models |
| <a id="gguf-support"></a>[GGUF](docs/gguf.md) | Run FLUX.2 Klein GGUF models |
| <a id="image-edit"></a>[Image editing](docs/image-editing.md) | Supported image editing models and prompt presets |
| <a id="useloramodels"></a>[LoRA](docs/models.md#useloramodels) | Download and use LoRA models |
| <a id="usecontrolnet"></a>[ControlNet](docs/models.md#usecontrolnet) | Download and use ControlNet models |

### Performance and hardware

| Topic | Description |
| ----- | ----------- |
| <a id="fast-inference-benchmarks"></a>[Benchmarks](docs/benchmarks.md) | Latency of the fast 1 to 3 step models and benchmark scripts |
| <a id="ai-pc-support"></a>[Intel AI PC](docs/ai-pc.md) | Use the GPU and NPU of an Intel AI PC |

### Integrations

| Topic | Description |
| ----- | ----------- |
| <a id="apisupport"></a>[REST API](docs/integrations.md#apisupport) | API endpoints and web server mode |
| <a id="mcpsupport"></a>[MCP server](docs/integrations.md#mcpsupport) | Start the MCP server and connect Claude desktop |
| <a id="openwebuisupport"></a>[Open WebUI](docs/integrations.md#openwebuisupport) | Generate images from Open WebUI |
| <a id="comfyuisupport"></a>[ComfyUI](docs/integrations.md#comfyuisupport) | Use FastSD with the ComfyUI-FastSDCPU node |
| <a id="gimpplugin"></a>[GIMP](docs/integrations.md#gimpplugin) | Use FastSD in GIMP with Intel's OpenVINO™ AI Plugins |

## Architecture

FastSD CPU has a loosely coupled architecture that is easy to maintain and extend.

- **Separation of concerns** - the diffusion pipelines (PyTorch, OpenVINO and GGUF) are decoupled from the user interfaces
- **Interface flexibility** - one engine powers the desktop GUI, the Web UI and the command line
- **Extensibility** - the modular design makes it easy to add features such as the MCP server and plugins for apps like GIMP

![FastSD CPU architecture](https://raw.githubusercontent.com/rupeshs/fastsdcpu/refs/heads/main/docs/images/fastsdcpu-architecture.png)

## Contributors

Original author and maintainer - [Rupesh Sreeraman](https://github.com/rupeshs)

Thanks to all contributors for their time and hard work, and to [Autantpourmoi](https://github.com/Autantpourmoi) for Mac testing and WGNW_MGM for Raspberry Pi 4 testing.

<a href="https://github.com/rupeshs/fastsdcpu/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=rupeshs/fastsdcpu" alt="FastSD CPU contributors" />
</a>

## License

FastSD CPU is available as open source under the [MIT license](LICENSE). The models have their own licenses, and some of them are for non-commercial use only.

## Disclaimer

Users are granted the freedom to create images using this tool, but they are obligated to comply with local laws and utilize it responsibly. The developers will not assume any responsibility for potential misuse by users.
