# OpenVINO

[← Back to README](../Readme.md)

<a id="openvino"></a>

FastSD CPU uses [OpenVINO](https://www.intel.com/content/www/us/en/developer/tools/openvino-toolkit/overview.html) to speed up inference. It is about 2x faster than PyTorch, see the [benchmarks](benchmarks.md).

- [Use an OpenVINO model](#use-openvino)
- [Default models](#openvino-models)
- [Tiny AutoEncoder](#openvino-taesd)
- [Model notes](#openvino-model-notes): [Iris 3B](#iris-openvino), [FLUX.3 Image Klein](#flux3-openvino), [Fibo 2.0 Edit Turbo](#fibo2-openvino), [Qwen-Image 2.1](#qwen-image-openvino)
- [Convert your own model](#convert-openvino)
- [Add a model to FastSD CPU](#add-openvino-model)

<a id="use-openvino"></a>

## Use an OpenVINO model

In the Web UI:

1. Select the **LCM-OpenVINO** mode.
2. Open the **Models** tab and choose a model from the **LCM OpenVINO model** list.
3. Open the **Generation Settings** tab and set the inference steps for the model, see the [table below](#openvino-models).

From the command line:

```bash
python src/app.py --use_openvino --openvino_lcm_model_id "rupeshs/sd-turbo-openvino" --prompt "a cute cat" --inference_steps 1
```

The model is downloaded from Hugging Face on first use.

OpenVINO runs on the CPU by default. To use an Intel GPU or NPU, set the `DEVICE` environment variable, see [Intel AI PC](ai-pc.md).

<a id="openvino-models"></a>

## Default models

These models are listed in `configs/openvino-lcm-models.txt`. The default is `rupeshs/sd-turbo-openvino`.

### Stable Diffusion models

| Model | Type | Steps | Notes |
| ----- | ---- | ----- | ----- |
| [rupeshs/sd-turbo-openvino](https://huggingface.co/rupeshs/sd-turbo-openvino) | SD Turbo | 1 | Default model, research use only |
| [rupeshs/sdxs-512-0.9-openvino](https://huggingface.co/rupeshs/sdxs-512-0.9-openvino) | SDXS-512-0.9 | 1 | Fastest model, experimental, text to image only |
| [rupeshs/hyper-sd-sdxl-1-step-openvino-int8](https://huggingface.co/rupeshs/hyper-sd-sdxl-1-step-openvino-int8) | Hyper-SD SDXL | 1 | int8 |
| [rupeshs/SDXL-Lightning-2steps-openvino-int8](https://huggingface.co/rupeshs/SDXL-Lightning-2steps-openvino-int8) | SDXL Lightning | 2 | int8 |
| [rupeshs/sdxl-turbo-openvino-int8](https://huggingface.co/rupeshs/sdxl-turbo-openvino-int8) | SDXL Turbo | 1 | int8, research use only |
| [rupeshs/LCM-dreamshaper-v7-openvino](https://huggingface.co/rupeshs/LCM-dreamshaper-v7-openvino) | SD 1.5, LCM-LoRA fused | 4 | Dreamshaper v7 |
| [Disty0/LCM_SoteMix](https://huggingface.co/Disty0/LCM_SoteMix) | SD 1.5, LCM | 4 to 8 | Anime style |
| [rupeshs/sd15-lcm-square-openvino-int8](https://huggingface.co/rupeshs/sd15-lcm-square-openvino-int8) | SD 1.5, LCM | About 4 | For the Intel [NPU](ai-pc.md#npu) |

The int8 SDXL models are compressed with [NNCF](https://github.com/openvinotoolkit/nncf), which reduces the size from about 10 GB to under 5 GB.

### Diffusion transformer models

| Model | Type | Steps | Text to image | Image editing | Notes |
| ----- | ---- | ----- | ------------- | ------------- | ----- |
| [OpenVINO/FLUX.1-schnell-int4-ov](https://huggingface.co/OpenVINO/FLUX.1-schnell-int4-ov) | FLUX.1 schnell | 1 to 4 | Yes | No | int4, needs around 30 GB RAM, see [benchmarks](benchmarks.md) |
| [rupeshs/sana-sprint-0.6b-openvino-int4](https://huggingface.co/rupeshs/sana-sprint-0.6b-openvino-int4) | SANA Sprint 0.6B | 1 to 4 | Yes | No | int4 |
| [rupeshs/flux2-klein-4b-int4-ov](https://huggingface.co/rupeshs/flux2-klein-4b-int4-ov) | FLUX.2 klein 4B | 3 to 4 | Yes | Yes | int4 |
| [rupeshs/iris-3b-int8-ov](https://huggingface.co/rupeshs/iris-3b-int8-ov) | Iris 3B Turbo | 4 | Yes | No | int8, 1024 x 1024 only, [notes](#iris-openvino) |
| [rupeshs/flux3-image-klein-int4-ov](https://huggingface.co/rupeshs/flux3-image-klein-int4-ov) | FLUX.3 Image Klein | 2 to 4 | Yes | Yes | int4, [notes](#flux3-openvino) |
| [rupeshs/fibo2-edit-turbo-int4-ov](https://huggingface.co/rupeshs/fibo2-edit-turbo-int4-ov) | Fibo 2.0 Edit Turbo | 4 | No | Yes | int4, non-commercial, [notes](#fibo2-openvino) |
| [rupeshs/qwen-image-2.1-dmd2-2step-ov-int4](https://huggingface.co/rupeshs/qwen-image-2.1-dmd2-2step-ov-int4) | Qwen-Image 2.1 DMD2 | 2 | Yes | Yes | int4, non-commercial, [notes](#qwen-image-openvino) |

For image editing see [Image editing](image-editing.md).

<a id="openvino-taesd"></a>

## Tiny AutoEncoder

Turn on the Tiny AutoEncoder for faster decoding, with a small loss of quality. FastSD CPU downloads the right one for the model:

- SD models - [rupeshs/taesd-ov](https://huggingface.co/rupeshs/taesd-ov)
- SDXL models - [rupeshs/taesdxl-openvino](https://huggingface.co/rupeshs/taesdxl-openvino)
- FLUX.1 schnell - [rupeshs/taef1-openvino](https://huggingface.co/rupeshs/taef1-openvino)

It is not supported with FLUX.2 klein, FLUX.3, Iris, Fibo 2.0, Qwen-Image and the NPU model, and has no effect with SANA Sprint.

<a id="openvino-model-notes"></a>

## Model notes

<a id="iris-openvino"></a>

### Iris 3B Turbo (pixel-space)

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

To use it, select the **LCM-OpenVINO** mode, choose `rupeshs/iris-3b-int8-ov` and use these settings:

- Image size 1024 x 1024
- Inference steps 4
- Negative prompt empty, Tiny AutoEncoder off

> [!NOTE]
> - Only text to image generation is supported
> - Guidance scale, LoRA and ControlNet have no effect
> - Tested on CPU and iGPU

<a id="flux3-openvino"></a>

### FLUX.3 Image Klein

FastSD CPU supports [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) in OpenVINO mode, for both text to image and image editing. The model is the 5.6B Klein base with a [4-step distillation LoRA](https://huggingface.co/Muinez/flux3-klein-distil-4step) merged into the DiT, so it needs only 2 to 4 steps.

- *FLUX.3 Image Klein OpenVINO int4* - [rupeshs/flux3-image-klein-int4-ov](https://huggingface.co/rupeshs/flux3-image-klein-int4-ov)

The DiT and the Qwen3-VL text encoder are compressed to int4 (NNCF weight compression), and the VAE stays FP16. This brings the 20.5 GB original download down to **5.6 GB**.

| Item            | Value                                         |
| --------------- | --------------------------------------------- |
| Model size      | 5.6 GB (int4)                                 |
| System RAM      | Around 8 to 9 GB at 512 x 512                 |
| Image size      | Width and height must be multiples of 16      |
| Steps           | 4 (2 steps gives good results at 1024 x 1024) |
| Latency         | ~36 s, text to image, 512 x 512, 4 steps, Intel Core i7-12700 |
| Latency (edit)  | ~72 s, 1 reference image, 512 x 512, 4 steps, Intel Core i7-12700 |

To use it, select the **LCM-OpenVINO** mode and choose `rupeshs/flux3-image-klein-int4-ov`.

> [!NOTE]
> - Use long, descriptive prompts. FLUX.3 is trained on detailed scene captions, so describe the subject, setting, lighting, style and composition. There is no 77 token CLIP limit: the Qwen3-VL text encoder accepts prompts up to 4096 tokens
> - Guidance scale and negative prompt have no effect (the few-step model runs without CFG)
> - The weights are under the FLUX Kommunity License, and the text encoder is under Apache-2.0

<a id="fibo2-openvino"></a>

### Fibo 2.0 Edit Turbo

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

To use it, select the **LCM-OpenVINO** mode, choose `rupeshs/fibo2-edit-turbo-int4-ov` and use the **Edit Image** tab.

> [!NOTE]
> - Fibo 2.0 is trained on structured JSON captions (VGL). A plain edit instruction works, you can also pass a JSON caption of the result with an `edit_instruction` key, as [bria-vgl](https://github.com/Bria-AI/vgl) writes it
> - Guidance scale and negative prompt have no effect (the turbo model runs without CFG)
> - The weights are under the CC BY-NC 4.0 license, for **non-commercial use only**; commercial use needs an agreement with [Bria AI](https://platform.bria.ai/licensing/pricing?model=fibo-2)

<a id="qwen-image-openvino"></a>

### Qwen-Image 2.1 DMD2 2 steps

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

To use it, select the **LCM-OpenVINO** mode, choose `rupeshs/qwen-image-2.1-dmd2-2step-ov-int4` and set the inference steps to 2.

> [!NOTE]
> - Inference steps must be 2, any other value gives an error
> - Guidance scale has no effect (the 2-step model runs without CFG), negative prompt and Tiny AutoEncoder are not supported
> - The weights are under the [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE), for **non-commercial research and evaluation use only**

<a id="convert-openvino"></a>

## Convert your own model

Use [LCM OpenVINO Converter](https://github.com/rupeshs/lcm-openvino-converter) to convert SD 1.5, SDXL and SSD-1B models, including fine-tuned models, to LCM OpenVINO models that generate images in a few steps. It has a simple GUI and a command line, and can also make SD 1.5 models for the Intel NPU.

For installation and usage see the [converter readme](https://github.com/rupeshs/lcm-openvino-converter#readme). After the conversion, add the model to FastSD CPU as shown below.

<a id="add-openvino-model"></a>

## Add a model to FastSD CPU

1. Open `configs/openvino-lcm-models.txt` in a text editor.
2. Add the Hugging Face model ID or the full path of the local model folder on a new line, for example:

```text
rupeshs/sd-turbo-openvino
D:\models\my-lcm-model-openvino
```

3. Restart FastSD CPU and choose the model from the list.

> [!NOTE]
> FastSD CPU detects the model type from the model or folder name:
>
> - SDXL and SSD-1B models must have `xl` in the name
> - NPU models must have `square` in the name, and must be on Hugging Face, a local folder does not work
> - Do not use `square`, `flux`, `sana`, `iris`, `fibo2` or `qwen-image` in the name of other models

## Credits

- [deinferno](https://github.com/deinferno) for the OpenVINO model contribution
- [Disty0](https://github.com/Disty0) for the conversion script
