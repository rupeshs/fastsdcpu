# Features

[← Back to README](../Readme.md)

For the release history, see the [changelog](changelog.md).

## Image generation

- Text to image, image to image and image variations
- [Image editing](image-editing.md) with one or more input images
- Real-time text to image, generates images while you type (experimental)
- Fast inference in 1, 2 or 3 steps
- Image sizes of 256, 512, 768 and 1024
- Multiple image generation

## Models

- SD Turbo, SDXL Turbo and SDXS-512-0.9
- Hyper-SD and SDXL Lightning
- LCM models, including SDXL and SSD-1B
- LCM-LoRA with fine-tuned SD 1.5 and SDXL models, configured in a text file
- LCM-LoRA fused models for faster inference
- Single file Safetensors SD 1.5 and SDXL models, for example from Civitai (experimental)
- FLUX.1 schnell (OpenVINO, int4)
- SANA Sprint (OpenVINO)
- FLUX.2 klein 4B (OpenVINO), text to image and image editing
- [FLUX.3 Image Klein](openvino.md#flux3-openvino) (OpenVINO), text to image and image editing in 2 to 4 steps
- [Iris 3B Turbo](openvino.md#iris-openvino) (OpenVINO), pixel-space image generation without a VAE
- [Fibo 2.0 Edit Turbo](openvino.md#fibo2-openvino) (OpenVINO), instruction based image editing in 4 steps
- [Qwen-Image 2.1 DMD2](openvino.md#qwen-image-openvino) (OpenVINO), text to image and image editing in 2 steps
- Bonsai image (1 bit) and FLUX.2 Klein [GGUF models](gguf.md)

See [Models, LoRA and ControlNet](models.md) to configure the models.

## Performance and hardware

- [OpenVINO](openvino.md) support, including custom models
- 5.7x speedup with OpenVINO (2 steps, Tiny AutoEncoder)
- Tiny AutoEncoder for SD (TAESD), 1.4x speedup with moderate quality
- Tiny AutoEncoder for FLUX.1 ([TAEF1 OpenVINO](https://huggingface.co/rupeshs/taef1-openvino))
- Integrated GPU (iGPU) support with OpenVINO
- [Intel AI PC](ai-pc.md) support, with power efficient text to image, image to image and image variations on the NPU
- Token merging

## Extensions

- [LoRA](models.md#useloramodels), including multiple LoRA models
- [ControlNet v1.1](models.md#usecontrolnet) in LCM-LoRA mode
- ControlNet annotators: Canny, Depth, LineArt, MLSD, NormalBAE, Pose, SoftEdge and Shuffle
- 2x upscalers: EDSR (ONNX) and tiled SD upscale (experimental)
- 4x upscaler: AuraSR v2, based on GigaGAN

## Settings

- Inference steps (up to 25), guidance scale and seed
- Negative prompt in LCM-LoRA mode and with OpenVINO models, set the guidance scale above 1.0
- CLIP skip
- Optional safety checker, off by default
- Saves the images and the diffusion settings used to generate them

Some models do not support all the settings, see the [OpenVINO model notes](openvino.md#openvino-model-notes).

## Interfaces and platforms

- Web UI, desktop GUI (Qt) and command line, including an interactive command line mode
- Image to image and image variations in the desktop GUI
- [REST API](integrations.md#apisupport), [MCP server](integrations.md#mcpsupport) and [other integrations](integrations.md)
- Windows, Linux, macOS and Android (Termux + PRoot)

## Credits

Thanks to [monstruosoft](https://github.com/monstruosoft) for the tiled SD upscale, interactive command line, multiple LoRA, ControlNet, single file SDXL Safetensors, and desktop GUI image to image and image variations support.
