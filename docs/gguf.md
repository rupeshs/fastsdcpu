# GGUF

[← Back to README](../Readme.md)

<a id="gguf-support"></a>

FastSD CPU runs FLUX.2 Klein [GGUF](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) models with the [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) shared library.

| Item                | Value              |
| ------------------- | ------------------ |
| Quantization levels | 4-bit down to 1-bit |
| Supported mode      | Text to image      |
| Tested on           | Windows and Linux  |

## Download the files

1. Download the prebuilt stable-diffusion.cpp shared library and place it in the `fastsdcpu` folder:

   - Windows - [stable-diffusion.dll](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/stable-diffusion.dll)
   - Linux - [libstable-diffusion.so](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/libstable-diffusion.so)

2. Download one of the diffusion models, the LLM model and the VAE model, and place them in these folders:

   | Model | File | Folder |
   | ----- | ---- | ------ |
   | Diffusion model, 1-bit | [bonsai_image_4b-q1_0.gguf](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/bonsai_image_4b-q1_0.gguf) | `models/gguf/diffusion` |
   | Diffusion model, 4-bit | [flux-2-klein-4b-Q4_K_M.gguf](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/flux-2-klein-4b-Q4_K_M.gguf) | `models/gguf/diffusion` |
   | LLM model | [Qwen3-4B-Q4_K_M.gguf](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf) | `models/gguf/llm` |
   | VAE model | [ae.safetensors](https://huggingface.co/rupeshs/FastSD-Flux2-GGUF/blob/main/ae.safetensors) | `models/gguf/vae` |

## Generate an image

1. Start the Web UI and select the **GGUF** mode.
2. Open the **Models** tab and choose the GGUF diffusion, LLM and VAE models.
3. Enter your prompt and generate the image.

## Credits

The 1-bit GGUF quantization is by [Green-Sky](https://huggingface.co/Green-Sky/bonsai-image-binary-4B-GGUF), based on [prism-ml/bonsai-image-binary-4B-unpacked](https://huggingface.co/prism-ml/bonsai-image-binary-4B-unpacked) (Apache 2.0).
