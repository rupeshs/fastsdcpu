[![MseeP.ai Security Assessment Badge](https://mseep.net/pr/rupeshs-fastsdcpu-badge.png)](https://mseep.ai/app/rupeshs-fastsdcpu)

# FastSD CPU :sparkles:[![Mentioned in Awesome OpenVINO](https://awesome.re/mentioned-badge-flat.svg)](https://github.com/openvinotoolkit/awesome-openvino)

<div align="center">
  <a href="https://trendshift.io/repositories/3957" target="_blank"><img src="https://trendshift.io/api/badge/repositories/3957" alt="rupeshs%2Ffastsdcpu | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</div> 

FastSD CPU is a faster version of Stable Diffusion on CPU. Based on [Latent Consistency Models](https://github.com/luosiallen/latent-consistency-model) ,
[Adversarial Diffusion Distillation](https://nolowiz.com/fast-stable-diffusion-on-cpu-using-fastsd-cpu-and-openvino/) and distilled few steps models.
![FastSD CPU screenshot](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastsdcpu-webui.png)
The following interfaces are available :

- Desktop GUI, basic text to image generation (Qt,faster)
- WebUI (Advanced features,Lora,controlnet etc)
- CLI (CommandLine Interface)

🚀 Using **OpenVINO(SDXS-512-0.9)**, it took **0.82 seconds** (**820 milliseconds**) to create a single 512x512 image on a **Core i7-12700**.

## 📰 News
- **2026-12-12** - Added Qwen 2.1 Image DMD2 2 steps support and multiple image input edit 
- **2026-10-31** - Added Fibo 2.0 Edit Turbo support (OpenVINO, INT4), instruction based image editing (4 steps)
- **2026-10-25** - Added FLUX.3 Image Klein support (OpenVINO, INT4), text-to-image and image editing (2 to 4 steps)
- **2026-10-18** - Add Iris 3B Turbo OpenVINO support for pixel-space image generation (No VAE)
- **2026-07-05** - Add bonsai image (1 bit) GGUF support, Flux2 Klein GGUF support
- **2026-06-21** - Added FLUX.2-klein-4B support(OpenVINO), image editing support, photo restoration, colorization (2 to 4 steps)
- **2026-05-01** - Docker support, HF demo 
- **2025-12-22** - FastSD engine integrated into [Intel's OpenVINO™ AI Plugins for GIMP](https://github.com/intel/openvino-ai-plugins-gimp)
- **2025-05-17** - Added SANA Sprint(OpenVINO) support,Tiny AutoEncoder 1.3(Mocha Croissant) support
- **2025-04-20** - Added MCP server support,faster uv based installation,Claude desktop, Open WebUI support
- **2024-11-03** - Added Intel Core Ultra Series 2 (Lunar Lake) NPU support
- **2024-10-02** - Added GGUF diffusion model(Flux) support
- **2024-09-03** – Added Intel AI PC GPU, NPU support 🚀  

## Table of Contents 👇

- [Supported&nbsp;Platforms](#Supported&nbsp;platforms)
- [Dependencies](#dependencies)
- [Memory requirements](#memory-requirements)
- [Features](#features)
- [Architecture](#architecture)
- [Benchmarks](#fast-inference-benchmarks)
- [OpenVINO Support](#openvino)
- [Iris 3B OpenVINO (pixel-space)](#iris-openvino)
- [FLUX.3 Image Klein OpenVINO](#flux3-openvino)
- [Fibo 2.0 Edit Turbo OpenVINO](#fibo2-openvino)
- [Qwen-Image 2.1 DMD2 2 steps OpenVINO](#qwen-image-openvino)
- [Image Editing support](#image-edit)
- [Installation](#installation)
- [Real-time text to image (EXPERIMENTAL)](#real-time-text-to-image)
- [Models](#models)
- [How to use Lora models](#useloramodels)
- [How to use controlnet](#usecontrolnet)
- [Docker support](#dockersupport)
- [Android + Termux](#android)
- [Raspberry Pi 4](#raspberry)
- [API&nbsp;Support](#apisupport)
- [GGUF support (Flux)](#gguf-support)
- [AI PC Support - OpenVINO](#ai-pc-support)
- [MCP Server Support](#mcpsupport)
- [Open WebUI Support](#openwebuisupport)
- [ComfyUI support](#comfyuisupport)
- [GIMP Plugin](#gimpplugin)
- [License](#license)
- [Contributors](#contributors)

## Supported platforms⚡️

FastSD CPU works on the following platforms:

- Windows
- Linux
- Mac
- Android + Termux
- Raspberry PI 4

## Dependencies 📦

- Python 3.10 or higher
- [uv - fast Python package and project manager](https://docs.astral.sh/uv/)

## Memory requirements

Minimum system RAM requirement for FastSD CPU.

Model (LCM,OpenVINO): SD Turbo, 1 step, 512 x 512

Model (LCM-LoRA): Dreamshaper v8, 3 step, 512 x 512

| Mode                  | Min RAM       |
| --------------------- | ------------- |
| LCM                   | 2 GB          |
| LCM-LoRA              | 4 GB          |
| OpenVINO(Flux2)       | 8 GB          |
| OpenVINO(Iris 3B)(1024 x 1024)     | 8.4 GB        |

If we enable Tiny decoder(TAESD) we can save some memory(2GB approx) for example in OpenVINO mode memory usage will become 9GB.

:exclamation: Please note that guidance scale >1 increases RAM usage and slow inference speed.

## Features ✨

- Desktop GUI, web UI and CLI
- Supports 256,512,768,1024 image sizes
- Supports Windows,Linux,Mac
- Saves images and diffusion setting used to generate the image
- Settings to control,steps,guidance and seed
- Added safety checker setting
- Maximum inference steps increased to 25
- Added [OpenVINO](https://github.com/openvinotoolkit/openvino) support
- Fixed OpenVINO image reproducibility issue
- Fixed OpenVINO high RAM usage,thanks [deinferno](https://github.com/deinferno)
- Added multiple image generation support
- Application settings
- Added Tiny Auto Encoder for SD (TAESD) support, 1.4x speed boost (Fast,moderate quality)
- Safety checker disabled by default
- Added SDXL,SSD1B - 1B LCM models
- Added LCM-LoRA support, works well for fine-tuned Stable Diffusion model 1.5  or SDXL models
- Added negative prompt support in LCM-LoRA mode
- LCM-LoRA models can be configured using text configuration file
- Added support for custom models for OpenVINO (LCM-LoRA baked)
- OpenVINO models now supports negative prompt (Set guidance >1.0)
- Real-time inference support,generates images while you type (experimental)
- Fast 2,3 steps inference
- Lcm-Lora fused models for faster inference
- Supports integrated GPU(iGPU) using OpenVINO (export DEVICE=GPU)
- 5.7x speed using OpenVINO(steps: 2,tiny autoencoder)
- Image to Image support (Use Web UI)
- OpenVINO image to image support
- Fast 1 step inference (SDXL Turbo)
- Added SD Turbo support
- Added image to image support for Turbo models (Pytorch and OpenVINO)
- Added image variations support
- Added 2x upscaler (EDSR and Tiled SD upscale (experimental)),thanks [monstruosoft](https://github.com/monstruosoft) for SD upscale
- Works on Android + Termux + PRoot
- Added interactive CLI,thanks [monstruosoft](https://github.com/monstruosoft)
- Added basic lora support to CLI and WebUI
- ONNX EDSR 2x upscale
- Add SDXL-Lightning support
- Add SDXL-Lightning OpenVINO support (int8)
- Add multilora support,thanks [monstruosoft](https://github.com/monstruosoft)
- Add basic ControlNet v1.1 support(LCM-LoRA mode),thanks [monstruosoft](https://github.com/monstruosoft)
- Add ControlNet annotators(Canny,Depth,LineArt,MLSD,NormalBAE,Pose,SoftEdge,Shuffle)
- Add SDXS-512 0.9 support
- Add SDXS-512 0.9 OpenVINO,fast 1 step inference (0.8 seconds to generate 512x512 image)
- Default model changed to SDXS-512-0.9
- Faster realtime image generation
- Add NPU device check
- Revert default model to SDTurbo
- Update realtime UI
- Add hypersd support
- 1 step fast inference support for SDXL and SD1.5
- Experimental support for single file Safetensors SD 1.5/SDXL models(Civitai models), simply add local model path to configs/stable-diffusion-models.txt file.
- Add REST API support
- Add Aura SR (4x)/GigaGAN based upscaler support
- Add Aura SR v2 upscaler support
- Add FLUX.1 schnell OpenVINO int 4 support
- Add CLIP skip support
- Add token merging support
- Add Intel AI PC support
- AI PC NPU(Power efficient inference using OpenVINO) supports, text to image ,image to image and image variations support
- Add [TAEF1 (Tiny autoencoder for FLUX.1) openvino](https://huggingface.co/rupeshs/taef1-openvino) support
- Add Image to Image and Image Variations Qt GUI support,thanks [monstruosoft](https://github.com/monstruosoft)
- Add single file SDXL safetensor file support,thanks [monstruosoft](https://github.com/monstruosoft)
- Add FLUX.2-klein-4B OpenVINO support
- Add image editing support
- Add bonsai image (1 bit) GGUF support, Flux 2 Klein GGUF model support
- Add Iris 3B Turbo OpenVINO support for pixel-space image generation (VAE-free)
- Add FLUX.3 image kelin(OpenVINO) support, text to image and image editing(2 to 4 steps)
- Add Fibo 2.0 Edit Turbo (OpenVINO) support, instruction based image editing(4 steps)
- Add Qwen-Image 2.1 DMD2 (OpenVINO) support, text to image and image editing(2 steps)
- Add image editing with multiple input images

## Architecture

FastSDCPU follows a loosely coupled architecture focusing on maintainability and usability.

### Key Design Principles
**Separation of Concerns**: The core diffusion pipelines (Pytorch, OpenVINO, GGUF) are decoupled from the user interfaces.

**Interface Flexibility**: A unified underlying engine powers multiple frontend experiences seamlessly, including the Desktop GUI (Qt), the Advanced WebUI, and the Command Line Interface (CLI).

**Extensibility**: The modular setup allows easy integration of new features, such as the MCP server protocol and custom third-party plugins like GIMP.

![FastSDCPU Architecture](https://raw.githubusercontent.com/rupeshs/fastsdcpu/refs/heads/main/docs/images/fastsdcpu-architecture.png)

<a id="fast-inference-benchmarks"></a>

## Fast Inference Benchmarks

### 🚀 Fast 1 step inference with Hyper-SD

#### Stable diffuion 1.5

Works with LCM-LoRA mode.
Fast 1 step inference supported on `runwayml/stable-diffusion-v1-5` model,select `rupeshs/hypersd-sd1-5-1-step-lora` lcm_lora model from the settings.

#### Stable diffuion XL

Works with LCM and LCM-OpenVINO mode.

- *Hyper-SD SDXL 1 step* - [rupeshs/hyper-sd-sdxl-1-step](https://huggingface.co/rupeshs/hyper-sd-sdxl-1-step)

- *Hyper-SD SDXL 1 step OpenVINO* - [rupeshs/hyper-sd-sdxl-1-step-openvino-int8](https://huggingface.co/rupeshs/hyper-sd-sdxl-1-step-openvino-int8)

#### Inference Speed

Tested on Core i7-12700 to generate **768x768** image(1 step).

| Diffusion Pipeline    | Latency       |
| --------------------- | ------------- |
| Pytorch               | 19s           |
| OpenVINO              | 13s           |
| OpenVINO + TAESDXL    | 6.3s          |

### Fastest 1 step inference (SDXS-512-0.9)

:exclamation:This is an experimental model, only text to image workflow is supported.

#### Inference Speed

Tested on Core i7-12700 to generate **512x512** image(1 step).

**SDXS-512-0.9**

| Diffusion Pipeline    | Latency       |
| --------------------- | ------------- |
| Pytorch               | 4.8s          |
| OpenVINO              | 3.8s          |
| OpenVINO + TAESD      | **0.82s**     |

### 🚀 Fast 1 step inference (SD/SDXL Turbo - Adversarial Diffusion Distillation,ADD)

Added support for ultra fast 1 step inference using [sdxl-turbo](https://huggingface.co/stabilityai/sdxl-turbo) model

:exclamation: These SD turbo models are intended for research purpose only.

#### Inference Speed

Tested on Core i7-12700 to generate **512x512** image(1 step).

**SD Turbo**

| Diffusion Pipeline    | Latency       |
| --------------------- | ------------- |
| Pytorch               | 7.8s          |
| OpenVINO              | 5s            |
| OpenVINO + TAESD      | 1.7s          |

**SDXL Turbo**

| Diffusion Pipeline    | Latency       |
| --------------------- | ------------- |
| Pytorch               | 10s           |
| OpenVINO              | 5.6s          |
| OpenVINO + TAESDXL    | 2.5s          |

### 🚀 Fast 2 step inference (SDXL-Lightning - Adversarial Diffusion Distillation)

SDXL-Lightning works with LCM and LCM-OpenVINO mode.You can select these models from app settings.

Tested on Core i7-12700 to generate **768x768** image(2 steps).

| Diffusion Pipeline    | Latency       |
| --------------------- | ------------- |
| Pytorch               | 18s           |
| OpenVINO              | 12s           |
| OpenVINO + TAESDXL    | 10s           |

- *SDXL-Lightning* - [rupeshs/SDXL-Lightning-2steps](https://huggingface.co/rupeshs/SDXL-Lightning-2steps)

- *SDXL-Lightning OpenVINO* - [rupeshs/SDXL-Lightning-2steps-openvino-int8](https://huggingface.co/rupeshs/SDXL-Lightning-2steps-openvino-int8)

### 2 Steps fast inference (LCM)

FastSD CPU supports 2 to 3 steps fast inference using LCM-LoRA workflow. It works well with SD 1.5 models.

![2 Steps inference](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/2steps-inference.jpg)

### FLUX.1-schnell OpenVINO support

![FLUX Schenell OpenVINO](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastsdcpu_flux_on_cpu.png)

:exclamation: Important - Please note the following points with FLUX workflow

- As of now only text to image generation mode is supported
- Use OpenVINO mode
- Use int4 model - *rupeshs/FLUX.1-schnell-openvino-int4*
- 512x512 image generation needs around **30GB** system RAM

Tested on Intel Core i7-12700 to generate **512x512** image(3 steps).

| Diffusion Pipeline    | Latency       |
| --------------------- | ------------- |
| OpenVINO              | 4 min 30sec   |

### Benchmark scripts

To benchmark run the following batch file on Windows:

- `benchmark.bat` - To benchmark Pytorch
- `benchmark-openvino.bat` - To benchmark OpenVINO

Alternatively you can run benchmarks by passing `-b` command line argument in CLI mode.
<a id="openvino"></a>

## OpenVINO support

Fast SD CPU utilizes [OpenVINO](https://www.intel.com/content/www/us/en/developer/tools/openvino-toolkit/overview.html) to speed up the inference speed.
Thanks [deinferno](https://github.com/deinferno) for the OpenVINO model contribution.
We can get 2x speed improvement when using OpenVINO.
Thanks [Disty0](https://github.com/Disty0) for the conversion script.

### OpenVINO SDXL models

These are models converted to use directly use it with FastSD CPU. These models are compressed to int8 to reduce the file size (10GB to 4.4 GB) using [NNCF](https://github.com/openvinotoolkit/nncf)

- Hyper-SD SDXL 1 step - [rupeshs/hyper-sd-sdxl-1-step-openvino-int8](https://huggingface.co/rupeshs/hyper-sd-sdxl-1-step-openvino-int8)
- SDXL Lightning 2 steps - [rupeshs/SDXL-Lightning-2steps-openvino-int8](https://huggingface.co/rupeshs/SDXL-Lightning-2steps-openvino-int8)

### OpenVINO SD Turbo models

We have converted SD/SDXL Turbo models to OpenVINO for fast inference on CPU. These models are intended for research purpose only. Also we converted TAESDXL MODEL to OpenVINO and

- *SD Turbo OpenVINO* - [rupeshs/sd-turbo-openvino](https://huggingface.co/rupeshs/sd-turbo-openvino)
- *SDXL Turbo OpenVINO int8* - [rupeshs/sdxl-turbo-openvino-int8](https://huggingface.co/rupeshs/sdxl-turbo-openvino-int8)
- *TAESDXL OpenVINO* - [rupeshs/taesdxl-openvino](https://huggingface.co/rupeshs/taesdxl-openvino)

You can directly use these models in FastSD CPU.

<a id="iris-openvino"></a>

### Iris 3B Turbo OpenVINO support (pixel-space generation)

FastSD CPU supports [Iris-3B](https://huggingface.co/speridlabs/iris-3b) Turbo in OpenVINO mode. Iris is a pixel-space diffusion transformer: it generates the image pixels directly, with no VAE and no latents, so there is no VAE decode step.

- *Iris 3B Turbo OpenVINO int8* - [rupeshs/iris-3b-int8-ov](https://huggingface.co/rupeshs/iris-3b-int8-ov)

The model is compressed to int8 (weight compression, NNCF `INT8_ASYM`), giving a **6.9 GB** download (transformer and Qwen3-VL text encoder).

| Item            | Value                                |
| --------------- | ------------------------------------ |
| Model size      | 6.9 GB (int8)                        |
| Peak system RAM | ~8.4 GB                              |
| Image size      | 1024 x 1024 only                     |
| Steps           | 4 (1 to 3 also run, with rougher images) |
| Latency         | ~90 s per image, 4 steps, Core i7-12700 |

To use it, select OpenVINO mode, choose `rupeshs/iris-3b-int8-ov` and use these settings:

- Image size 1024 x 1024
- Inference steps 4
- Negative prompt empty, Tiny AutoEncoder off


:exclamation: Please note the following points with the Iris workflow:

- Only text to image generation is supported
- Guidance scale, LoRA and ControlNet have no effect
- Tested on CPU and iGPU

<a id="flux3-openvino"></a>

### FLUX.3 Image Klein OpenVINO support

FastSD CPU supports [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) in OpenVINO mode, for both text to image and image editing. The model is the 5.6B Klein base with a [4-step distillation LoRA](https://huggingface.co/Muinez/flux3-klein-distil-4step) merged into the DiT, so it needs only 2 to 4 steps.

- *FLUX.3 Image Klein OpenVINO int4* - [rupeshs/flux3-image-klein-int4-ov](https://huggingface.co/rupeshs/flux3-image-klein-int4-ov)

The DiT and the Qwen3-VL text encoder are compressed to int4 (NNCF weight compression), and the VAE stays FP16. This brings the 20.5 GB original download down to **5.6 GB**.
- 512x512 image generation needs around 8 to 9 GB system RAM

| Item            | Value                                         |
| --------------- | --------------------------------------------- |
| Model size      | 5.6 GB (int4)                                 |
| Image size      | Width and height must be multiples of 16      |
| Steps           | 4 (2 steps gives good results at 1024 x 1024) |
| Latency         | ~36 s, text to image, 512 x 512, 4 steps,Intel Core i7-12700 |
| Latency (edit)  | ~72 s, 1 reference image, 512 x 512, 4 steps,Intel Core i7-12700 |

To use it, select OpenVINO mode and choose `rupeshs/flux3-image-klein-int4-ov`. 

:exclamation: Please note the following points with the FLUX.3 workflow:
 - Use long, descriptive prompts. FLUX.3 is trained on detailed scene captions, so describe the subject, setting, lighting, style and composition. There is no 77 token CLIP limit: the Qwen3-VL text encoder accepts prompts up to 4096 tokens
- Guidance scale and negative prompt have no effect (the few-step model runs without CFG)
- The weights are under the FLUX Kommunity License, and the text encoder is under Apache-2.0

<a id="fibo2-openvino"></a>

### Fibo 2.0 Edit Turbo OpenVINO support

FastSD CPU supports [Fibo 2.0 Edit Turbo](https://huggingface.co/briaai/Fibo-2.0-edit-turbo) by Bria AI in OpenVINO mode, for image editing. It is an 8B flow-matching DiT distilled for 4-step editing without classifier-free guidance, with a Qwen3-VL-4B text encoder that sees the image to edit and the FLUX.2 VAE.

- *Fibo 2.0 Edit Turbo OpenVINO int4* - [rupeshs/fibo2-edit-turbo-int4-ov](https://huggingface.co/rupeshs/fibo2-edit-turbo-int4-ov)

The DiT is compressed to int4 and the Qwen3-VL language model to int8 (NNCF weight compression), the Qwen3-VL vision encoder and the VAE stay FP16.

| Item            | Value                                                                       |
| --------------- | --------------------------------------------------------------------------- |
| Task            | Image editing only (no text to image, use Fibo 2.0 Dev for that)             |
| Steps           | 4                                                                           |
| Image size      | The aspect ratio of the input image, at about the area of the width x height setting |
| Model size      | 8.8 GB (int4 DiT, int8 text encoder)                                        |
| Latency (edit)  | ~146 s, 560 x 448 (about 512 x 512), 4 steps, Intel Core i7-12700           |

To use it, select OpenVINO mode, choose `rupeshs/fibo2-edit-turbo-int4-ov` and use the Edit Image tab.

:exclamation: Please note the following points with the Fibo 2.0 workflow:
- Fibo 2.0 is trained on structured JSON captions (VGL). A plain edit instruction works, you can also pass a JSON caption of the result with an `edit_instruction` key, as [bria-vgl](https://github.com/Bria-AI/vgl) writes it
- Guidance scale and negative prompt have no effect (the turbo model runs without CFG)
- The weights are under the CC BY-NC 4.0 license, for **non-commercial use only**; commercial use needs an agreement with [Bria AI](https://platform.bria.ai/licensing/pricing?model=fibo-2)

<a id="qwen-image-openvino"></a>

### Qwen-Image 2.1 DMD2 2 steps OpenVINO support

FastSD CPU supports [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) in OpenVINO mode, for both text to image and image editing. The model is the 7B Qwen-Image 2.1 DiT with the [DMD2 2-step LoRA](https://huggingface.co/linoyts/Qwen-Image-2.1-DMD2-2steps) merged in, so it needs only 2 steps.

- *Qwen-Image 2.1 DMD2 2 steps OpenVINO int4* - [rupeshs/qwen-image-2.1-dmd2-2step-ov-int4](https://huggingface.co/rupeshs/qwen-image-2.1-dmd2-2step-ov-int4)

The DiT and the Qwen3-VL text and vision encoders are compressed to int4 (NNCF weight compression), and the VAE stays FP16.

| Item            | Value                                                                       |
| --------------- | --------------------------------------------------------------------------- |
| Task            | Text to image and image editing (up to 10 input images)                     |
| Steps           | 2 (fixed)                                                                   |
| Image size      | Text to image: width and height must be multiples of 32. Editing: the aspect ratio of the first input image, at about the area of the width x height setting |
| Model size      | 9.0 GB (int4)                                                               |
| Peak RAM        | ~21 GB text to image, ~22 GB edit with 1 input image, 512 x 512             |
| Latency         | ~31 s at 512 x 512, ~147 s at 1024 x 1024, text to image, 2 steps, Intel Core i7-12700 |
| Latency (edit)  | ~61 s with 1 input image, ~95 s with 2 input images, 512 x 512, 2 steps, Intel Core i7-12700 |

To use it, select OpenVINO mode, choose `rupeshs/qwen-image-2.1-dmd2-2step-ov-int4` and set the inference steps to 2.

:exclamation: Please note the following points with the Qwen-Image 2.1 workflow:
- Inference steps must be 2, any other value gives an error
- Guidance scale has no effect (the 2-step model runs without CFG), negative prompt and Tiny AutoEncoder are not supported
- The weights are under the [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE), for **non-commercial research and evaluation use only**

### Convert SD 1.5 models to OpenVINO LCM-LoRA fused models

We first creates LCM-LoRA baked in model,replaces the scheduler with LCM and then converts it into OpenVINO model. For more details check [LCM OpenVINO Converter](https://github.com/rupeshs/lcm-openvino-converter), you can use this tools to convert any StableDiffusion 1.5 fine tuned models to OpenVINO.

<a id="image-edit"></a>

## Image Editing Support

FastSD CPU supports image editing in OpenVINO mode with the following models:

| Model               | OpenVINO model                                                                                        | Steps  | Text to image | Details                                   |
| ------------------- | ----------------------------------------------------------------------------------------------------- | ------ | ------------- | ----------------------------------------- |
| FLUX.2-klein-4B     | [rupeshs/flux2-klein-4b-int4-ov](https://huggingface.co/rupeshs/flux2-klein-4b-int4-ov)               | 3 to 4 | Yes           | -                                         |
| FLUX.3 Image Klein  | [rupeshs/flux3-image-klein-int4-ov](https://huggingface.co/rupeshs/flux3-image-klein-int4-ov)         | 2 to 4 | Yes           | [Notes](#flux3-openvino)                  |
| Fibo 2.0 Edit Turbo | [rupeshs/fibo2-edit-turbo-int4-ov](https://huggingface.co/rupeshs/fibo2-edit-turbo-int4-ov)           | 4      | No, edit only | [Notes](#fibo2-openvino) (non-commercial) |
| Qwen-Image 2.1 DMD2 | [rupeshs/qwen-image-2.1-dmd2-2step-ov-int4](https://huggingface.co/rupeshs/qwen-image-2.1-dmd2-2step-ov-int4) | 2      | Yes           | [Notes](#qwen-image-openvino) (non-commercial) |

To edit an image, select OpenVINO mode, choose one of these models and use the Edit Image tab in the Web UI.

You can also add several images and combine them, up to 10 (5 for Fibo 2.0). Refer to them in upload order as *image 1*, *image 2*, e.g. *Dress the person in image 1 with the outfit from image 2*. The first image sets the aspect ratio of the output, and each extra image makes generation slower.

FastSD comes with following image editing prompt presets:

- Restore old photo
- Restore old photo and colorize
- Colorize photo
- Enhance photo
- Professional headshot

![Restore old photo](https://raw.githubusercontent.com/rupeshs/fastsdcpu/refs/heads/main/docs/images/fastsd-image-restoration.png)
*Restore an old photo using FastSDCPU image edit prompt preset*

![Restore old photo and colorize](https://raw.githubusercontent.com/rupeshs/fastsdcpu/refs/heads/main/docs/images/fastsd-restore-and-colorize.png)
*Restore an old photo and colorize using FastSDCPU image edit prompt preset*

<a id="real-time-text-to-image"></a>

## Real-time text to image (EXPERIMENTAL)

We can generate real-time text to images using FastSD CPU.

**CPU (OpenVINO)**

Near real-time inference on CPU using OpenVINO, run the `start-realtime.bat` batch file and open the link in browser (Resolution : 512x512,Latency : 0.82s on Intel Core i7)

Watch YouTube video :

[![IMAGE_ALT](https://img.youtube.com/vi/0XMiLc_vsyI/0.jpg)](https://www.youtube.com/watch?v=0XMiLc_vsyI)

## Models

To use single file [Safetensors](https://huggingface.co/docs/safetensors/en/index) SD 1.5/SDXL models(Civit AI) follow this [YouTube tutorial](https://www.youtube.com/watch?v=zZTfUZnXJVk). Use LCM-LoRA Mode for single file safetensors.

Fast SD supports LCM models and LCM-LoRA models.

### LCM Models

These models can be configured in `configs/lcm-models.txt` file.

### OpenVINO models

These are LCM-LoRA baked in models. These models can be configured in `configs/openvino-lcm-models.txt` file

### LCM-LoRA models

These models can be configured in `configs/lcm-lora-models.txt` file.

- *lcm-lora-sdv1-5* - distilled consistency adapter for [runwayml/stable-diffusion-v1-5](https://huggingface.co/runwayml/stable-diffusion-v1-5)
- *lcm-lora-sdxl* - Distilled consistency adapter for [stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
- *lcm-lora-ssd-1b* - Distilled consistency adapter for [segmind/SSD-1B](https://huggingface.co/segmind/SSD-1B)

These models are used with Stablediffusion base models `configs/stable-diffusion-models.txt`.

:exclamation: Currently no support for OpenVINO LCM-LoRA models.

### How to add new LCM-LoRA models

To add new model follow the steps:
For example we will add `wavymulder/collage-diffusion`, you can give Stable diffusion 1.5 Or SDXL,SSD-1B fine tuned models.

1. Open `configs/stable-diffusion-models.txt` file in text editor.
2. Add the model ID `wavymulder/collage-diffusion`  or locally cloned path.

Updated file as shown below :

```Lykon/dreamshaper-8
Fictiverse/Stable_Diffusion_PaperCut_Model
stabilityai/stable-diffusion-xl-base-1.0
runwayml/stable-diffusion-v1-5
segmind/SSD-1B
stablediffusionapi/anything-v5
wavymulder/collage-diffusion
```

Similarly we can update `configs/lcm-lora-models.txt` file with lcm-lora ID.

### How to use LCM-LoRA models offline

Please follow the steps to run LCM-LoRA models offline :

- In the settings ensure that  "Use locally cached model" setting is ticked.
- Download the model for example `latent-consistency/lcm-lora-sdv1-5`
Run the following commands:

```
git lfs install
git clone https://huggingface.co/latent-consistency/lcm-lora-sdv1-5
```

Copy the cloned model folder path for example "D:\demo\lcm-lora-sdv1-5" and update the `configs/lcm-lora-models.txt` file as shown below :

```
D:\demo\lcm-lora-sdv1-5
latent-consistency/lcm-lora-sdxl
latent-consistency/lcm-lora-ssd-1b
```

- Open the app and select the newly added local folder in the combo box menu.
- That's all!
<a id="useloramodels"></a>

## How to use Lora models

Place your lora models in "lora_models" folder. Use LCM or LCM-Lora mode.
You can download lora model (.safetensors/Safetensor) from [Civitai](https://civitai.com/) or [Hugging Face](https://huggingface.co/)
E.g: [cutecartoonredmond](https://civitai.com/models/207984/cutecartoonredmond-15v-cute-cartoon-lora-for-liberteredmond-sd-15?modelVersionId=234192)
<a id="usecontrolnet"></a>

## ControlNet support

We can use ControlNet in LCM-LoRA mode.

Download ControlNet models from [ControlNet-v1-1](https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors/tree/main).Download and place controlnet models in "controlnet_models" folder.

Use the medium size models (723 MB)(For example : <https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors/blob/main/control_v11p_sd15_canny_fp16.safetensors>)

## Installation

### FastSD CPU on Windows

![FastSD CPU Desktop GUI Screenshot](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastsdcpu-gui.jpg)

:exclamation:**You must have a working Python and uv installation.(Recommended : Python 3.10 or higher )**

To install FastSD CPU on Windows run the following steps :

- Clone/download this repo or download [release](https://github.com/rupeshs/fastsdcpu/releases).
- Double click `install.bat`  (It will take some time to install,depending on your internet speed.)
- You can run in desktop GUI mode or web UI mode.

#### Desktop GUI

- To start desktop GUI double click `start.bat`

#### Web UI

- To start web UI double click `start-webui.bat`

### FastSD CPU on Linux

:exclamation:**Ensure that you have Python 3.10 and uv installed.**

- Clone/download this repo or download [release](https://github.com/rupeshs/fastsdcpu/releases).
- In the terminal, enter into fastsdcpu directory
- Run the following command

  `chmod +x install.sh`

  `./install.sh`

#### To start Desktop GUI

  `./start.sh`

#### To start Web UI

  `./start-webui.sh`

### FastSD CPU on Mac

![FastSD CPU running on Mac](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastsdcpu-mac-gui.jpg)

:exclamation:**Ensure that you have Python 3.9 or 3.10 or 3.11 version installed.**

Run the following commands to install FastSD CPU on Mac :

- Clone/download this repo or download [release](https://github.com/rupeshs/fastsdcpu/releases).
- In the terminal, enter into fastsdcpu directory
- Run the following command

  `chmod +x install-mac.sh`

  `./install-mac.sh`

#### To start Desktop GUI

  `./start.sh`

#### To start Web UI

  `./start-webui.sh`

Thanks [Autantpourmoi](https://github.com/Autantpourmoi) for Mac testing.

:exclamation:We don't support OpenVINO on Mac (M1/M2/M3 chips, but *does* work on Intel chips).

If you want to increase image generation speed on Mac(M1/M2 chip) try this:

`export DEVICE=mps` and start app `start.sh`

#### Web UI screenshot

![FastSD CPU WebUI Screenshot](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastcpu-webui.png)

### Google Colab

Due to the limitation of using CPU/OpenVINO inside colab, we are using GPU with colab.
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1SuAqskB-_gjWLYNRFENAkIXZ1aoyINqL?usp=sharing)

### CLI mode (Advanced users)

![FastSD CPU CLI Screenshot](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastcpu-cli.png)

 Open the terminal and enter into fastsdcpu folder.
 Activate virtual environment using the command:

##### Windows users

 (Suppose FastSD CPU available in the directory "D:\fastsdcpu")
  `D:\fastsdcpu\env\Scripts\activate.bat`

##### Linux users

  `source env/bin/activate`

Start CLI  `src/app.py -h`
<a id="dockersupport"></a>
## Docker support

To run FastSDCPU using docker run the following command:

`docker compose up`

<a id="android"></a>

## Android (Termux + PRoot)

FastSD CPU running on Google Pixel 7 Pro.

![FastSD CPU Android Termux Screenshot](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/fastsdcpu-android-termux-pixel7.png)

### Install FastSD CPU on Android

Follow this guide to install FastSD CPU on Android + Termux [How To Install and Run FastSD CPU on Android + Temux – Step By Step Guide [Updated]](https://nolowiz.com/how-to-install-and-run-fastsd-cpu-on-android-temux-step-by-step-guide/)

<a id="raspberry"></a>

## Raspberry PI 4 support

Thanks [WGNW_MGM] for Raspberry PI 4 testing.FastSD CPU worked without problems.
System configuration - Raspberry Pi 4 with 4GB RAM, 8GB of SWAP memory.

<a id="apisupport"></a>

## API support

![FastSD CPU API documentation](https://raw.githubusercontent.com/rupeshs/fastsdcpu/add-basic-api-support/docs/images/fastsdcpu-api.png)

FastSD CPU supports basic API endpoints. Following API endpoints are available :

- /api/info - To get system information
- /api/config - Get configuration
- /api/models - List all available models
- /api/generate - Generate images (Text to image,image to image)

To start FastAPI in webserver mode run:
``python src/app.py --api``

or use  `start-webserver.sh` for Linux and  `start-webserver.bat` for Windows.

Access API documentation locally at <http://localhost:8000/api/docs> .

Generated image is JPEG image encoded as base64 string.
In the image-to-image mode input image should be encoded as base64 string.

To generate an image a minimal request `POST /api/generate` with body :

```
{
    "prompt": "a cute cat",
    "use_openvino": true
}
```

<a id="gguf-support"></a>

## GGUF Support - Flux 2 (Lower Quantization)

[GGUF](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) models for Flux 2 are supported via the [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) shared library. Currently, the Flux 2 Klein model is supported.

To use a GGUF model, open the web UI and select GGUF mode.

- **Quantization levels:** 4-bit down to 1-bit
- **Supported mode:** Text-to-image
- **Tested on:** Windows, Linux

### How to run Flux 2 klein GGUF model 

- Download stablediffusion.cpp prebuilt shared library and place it inside fastsdcpu folder
  For Windows users, download [stable-diffusion.dll](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/stable-diffusion.dll)

  For Linux users download [libstable-diffusion.so](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/libstable-diffusion.so)

  You can also build the library manully by following the guide *"Build stablediffusion.cpp shared library for GGUF flux model support"*

- 1 bit model - Download **diffusion model** from [bonsai_image_4b-q1_0](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/bonsai_image_4b-q1_0.gguf) and place it inside `models/gguf/diffusion` directory
- 4 bit model - Download **diffusion model** from [flux-2-klein-4b-Q4_K_M.gguf](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/flux-2-klein-4b-Q4_K_M.gguf) and place it inside `models/gguf/diffusion` directory
- Download **LLM model** from [Qwen3-4B-Q4_K_M.gguf](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf) and place it inside `models/gguf/llm` directory
- Download **VAE model** from [ae.safetensors](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/ae.safetensors) and place it inside `models/gguf/vae` directory
- Start web UI and select GGUF mode
- Select the models settings tab and select GGUF diffusion,LLM and VAE models.
- Enter your prompt and generate image

**Credit:** 1-bit GGUF quantization by [Green-Sky](https://huggingface.co/Green-Sky/bonsai-image-binary-4B-GGUF), based on [prism-ml/bonsai-image-binary-4B-unpacked](https://huggingface.co/prism-ml/bonsai-image-binary-4B-unpacked) (Apache 2.0).

<a id="ai-pc-support"></a>

## Intel AI PC support - OpenVINO (CPU, GPU, NPU)

Fast SD now supports AI PC with Intel® Core™ Ultra Processors. [To learn more about AI PC and OpenVINO](https://nolowiz.com/ai-pc-and-openvino-quick-and-simple-guide/).

### GPU

For GPU mode `set device=GPU` and run webui. FastSD GPU benchmark on AI PC as shown below.

![FastSD AI PC Arc GPU benchmark](https://raw.githubusercontent.com/rupeshs/fastsdcpu/main/docs/images/ARCGPU.png)

### NPU

FastSD CPU now supports power efficient NPU (Neural Processing Unit) that comes with Intel Core Ultra processors.

FastSD tested with following Intel processor's NPUs:

- Intel Core Ultra Series 1 (Meteor Lake)
- Intel Core Ultra Series 2 (Lunar Lake)

Currently FastSD support this model for NPU  [rupeshs/sd15-lcm-square-openvino-int8](https://huggingface.co/rupeshs/sd15-lcm-square-openvino-int8).

Supports following modes on NPU :

- Text to image
- Image to image
- Image variations

To run model in NPU follow these steps (Please make sure that your AI PC's NPU driver is the latest):

- Start webui
- Select LCM-OpenVINO mode
- Select the models settings tab and select OpenVINO model `rupeshs/sd15-lcm-square-openvino-int8`
- Set device envionment variable `set DEVICE=NPU`
- Now it will run on the NPU

This is heterogeneous computing since text encoder and Unet will use NPU and VAE will use GPU for processing. Thanks to OpenVINO.

Please note that tiny auto encoder will not work in NPU mode.

*Thanks to Intel for providing AI PC dev kit and Tiber cloud access to test FastSD, special thanks to [Pooja Baraskar](https://github.com/Pooja-B),[Dmitriy Pastushenkov](https://github.com/DimaPastushenkov).*

<a id="mcpsupport"></a>

## MCP Server Support

FastSDCPU now supports [MCP(Model Context Protocol)](https://modelcontextprotocol.io/introduction) server.

- Start FastSDCPU MCP server:
``python src/app.py --mcp``
or
Run  `start-mcpserver.sh` for Linux and  `start-mcpserver.bat` for Windows.

FastSDCPU MCP server will be running at <http://127.0.0.1:8000/mcp>

It can be used with AI apps that support MCP protocol for example [Claude desktop](https://claude.ai/download)

Note:  OpenWebUI not directly using MCP protocol it is based on OpenAPI protocol.

### Claude desktop

To connect with FastSD MCP server first configure Claude desktop :

- First configure Claude desktop,open File - >Settings -> Developer - Edit config
- Add below config(Also ensure that node.js installed on your machine)

```json
{
  "mcpServers": {
    "fastsdcpu": {
      "command": "npx",
      "args": [
        "mcp-remote",
        "http://127.0.0.1:8000/mcp"
      ]
    }
  }
}
```

- Restart Claude desktop
- Give a sample prompt to generate image "create image of a cat"

Screenshot of Claude desktop accessing **Intel AI PC NPU** to generate an image using the FastSD MCP server

![Claude desktop FastSD CPU AIPC NPU](https://raw.githubusercontent.com/rupeshs/fastsdcpu/refs/heads/add-mcp-server-support/docs/images/fastsdcpu_claude.jpg)

<a id="openwebuisupport"></a>

## Open WebUI Support

The FastSDCPU can be used with [OpenWebUI](https://github.com/open-webui/open-webui) for local image generation using LLM and tool calling.

Follow the below steps to FastSD to use with Open WebUI.

- Start FastSDCPU MCP server:
``python src/app.py --mcp``
or
Run  `start-mcpserver.sh` for Linux and  `start-mcpserver.bat` for Windows.

- Update server URL in the settings page as shown below

![OpenWebUI Settings](https://raw.githubusercontent.com/rupeshs/fastsdcpu/refs/heads/add-mcp-server-support/docs/images/openwebui-settings.png)

- Change chat controls setting "Function Calling" to "Native"

- Generate image using text prompt (Qwen 2.5 7B model used for the demo)

![OpenWebUI FastSD MCP Server](https://raw.githubusercontent.com/rupeshs/fastsdcpu/refs/heads/add-mcp-server-support/docs/images/openwebui-fastsd.jpg)

<a id="comfyuisupport"></a>

## ComfyUI support

FastSD can be used with ComfyUI with [ComfyUI-FastSDCPU node](https://github.com/rupeshs/ComfyUI-FastSDCPU). To use it follow this [step by step guide](https://nolowiz.com/how-to-use-comfyui-with-fastsdcpu-and-openvino/). To use NPU set environment variable "DEVICE=NPU" and choose "rupeshs/sd15-lcm-square-openvino-int8" as your OpenVINO Model.

![Comfyui OpenVINO text to image workflow](https://raw.githubusercontent.com/rupeshs/fastsdcpu/refs/heads/add-sana-sprint-support/docs/images/comfyui-workflow.png)

## License

The fastsdcpu project is available as open source under the terms of the [MIT license](https://github.com/rupeshs/fastsdcpu/blob/main/LICENSE)

<a id="gimpplugin"></a>

## GIMP Plugin
FastSD engine integrated into [Intel's OpenVINO™ AI Plugins for GIMP](https://github.com/intel/openvino-ai-plugins-gimp). It supports CPU/GPU and NPU and AI PC. Thanks to Intel for providing access to [Intel® Tiber™ AI Cloud](https://developer.habana.ai/intel-ai-cloud/) to develop and test with latest AI PC( Intel Core Ultra Series 2).

For more details check this [readme](https://github.com/intel/openvino-ai-plugins-gimp?tab=readme-ov-file#fastsd-plugin).


## Disclaimer

Users are granted the freedom to create images using this tool, but they are obligated to comply with local laws and utilize it responsibly. The developers will not assume any responsibility for potential misuse by users.

<a id="contributors"></a>

## Thanks to all our contributors

Original Author & Maintainer  - [Rupesh Sreeraman](https://github.com/rupeshs)

We thank all contributors for their time and hard work!

<a href="https://github.com/rupeshs/fastsdcpu/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=rupeshs/fastsdcpu" />
</a>
