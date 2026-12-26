# Changelog

[← Back to README](../Readme.md)

For the current list of features, see [Features](features.md).

## 2026

- **2026-12-12** - Qwen-Image 2.1 DMD2 (2 steps) support and image editing with multiple input images
- **2026-10-31** - Fibo 2.0 Edit Turbo support (OpenVINO, int4), instruction based image editing in 4 steps
- **2026-10-25** - FLUX.3 Image Klein support (OpenVINO, int4), text to image and image editing in 2 to 4 steps
- **2026-10-18** - Iris 3B Turbo support (OpenVINO), pixel-space image generation without a VAE
- **2026-07-05** - Bonsai image (1 bit) and FLUX.2 Klein GGUF support
- **2026-06-21** - FLUX.2 klein 4B support (OpenVINO), image editing, photo restoration and colorization in 2 to 4 steps
- **2026-05-01** - Docker support and Hugging Face demo

## 2025

- **2025-12-22** - FastSD engine integrated into [Intel's OpenVINO™ AI Plugins for GIMP](https://github.com/intel/openvino-ai-plugins-gimp)
- **2025-05-17** - SANA Sprint (OpenVINO) and Tiny AutoEncoder 1.3 (Mocha Croissant) support
- **2025-04-20** - MCP server, Claude desktop and Open WebUI support, and faster installation with uv

## 2024

- **2024-11-03** - Intel Core Ultra Series 2 (Lunar Lake) NPU support
- **2024-10-02** - GGUF diffusion model (FLUX) support
- **2024-09-03** - Intel AI PC GPU and NPU support

## Undated changes

- Default model changed to SDXS-512-0.9, and later back to SD Turbo
- Maximum inference steps increased to 25
- Safety checker setting added, and the safety checker disabled by default
- Faster real-time image generation and an updated real-time UI
- NPU device check added
- OpenVINO image reproducibility issue fixed
- OpenVINO high RAM usage fixed, thanks to [deinferno](https://github.com/deinferno)
