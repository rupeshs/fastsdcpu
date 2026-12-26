# Models, LoRA and ControlNet

[← Back to README](../Readme.md)

- [Model configuration](#model-configuration)
- [Add a base model](#add-a-base-model)
- [Use single file Safetensors models](#use-single-file-safetensors-models)
- [Use LCM-LoRA models offline](#use-lcm-lora-models-offline)
- [LoRA](#useloramodels)
- [ControlNet](#usecontrolnet)

## Model configuration

The models for each mode are listed in text files in the `configs` folder, one model per line:

| Mode         | Models               | File                                  |
| ------------ | -------------------- | ------------------------------------- |
| LCM          | LCM models           | `configs/lcm-models.txt`              |
| LCM-LoRA     | LCM-LoRA models      | `configs/lcm-lora-models.txt`         |
| LCM-LoRA     | Base models          | `configs/stable-diffusion-models.txt` |
| LCM-OpenVINO | [OpenVINO models](openvino.md) | `configs/openvino-lcm-models.txt` |

For GGUF mode, see [GGUF](gguf.md).

LCM-LoRA mode combines a Stable Diffusion base model with an LCM-LoRA model, which is a distilled consistency adapter for that type of base model:

| LCM-LoRA model | Base model |
| -------------- | ---------- |
| `latent-consistency/lcm-lora-sdv1-5` | [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| `latent-consistency/lcm-lora-sdxl` | [Stable Diffusion XL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| `latent-consistency/lcm-lora-ssd-1b` | [SSD-1B](https://huggingface.co/segmind/SSD-1B) |

> [!NOTE]
> LCM-LoRA models are not supported with OpenVINO.

## Add a base model

You can add fine-tuned SD 1.5, SDXL and SSD-1B models to LCM-LoRA mode. For example, to add `wavymulder/collage-diffusion`:

1. Open `configs/stable-diffusion-models.txt` in a text editor.
2. Add the model ID, or the path of a locally cloned model, on a new line:

   ```text
   Lykon/dreamshaper-8
   Fictiverse/Stable_Diffusion_PaperCut_Model
   stabilityai/stable-diffusion-xl-base-1.0
   runwayml/stable-diffusion-v1-5
   segmind/SSD-1B
   stablediffusionapi/anything-v5
   prompthero/openjourney-v4
   wavymulder/collage-diffusion
   ```

To add an LCM-LoRA model, add its ID to `configs/lcm-lora-models.txt` in the same way.

## Use single file Safetensors models

To use a single file [Safetensors](https://huggingface.co/docs/safetensors/en/index) SD 1.5 or SDXL model, for example from Civitai, add its local path to `configs/stable-diffusion-models.txt` and use LCM-LoRA mode. This feature is experimental. See the [YouTube tutorial](https://www.youtube.com/watch?v=zZTfUZnXJVk).

## Use LCM-LoRA models offline

1. Clone the model, for example `latent-consistency/lcm-lora-sdv1-5`:

   ```bash
   git lfs install
   git clone https://huggingface.co/latent-consistency/lcm-lora-sdv1-5
   ```

2. Add the path of the cloned folder, for example `D:\demo\lcm-lora-sdv1-5`, to `configs/lcm-lora-models.txt`:

   ```text
   D:\demo\lcm-lora-sdv1-5
   latent-consistency/lcm-lora-sdxl
   latent-consistency/lcm-lora-ssd-1b
   ```

3. Start the app and turn on **Use locally cached model or downloaded model folder(offline)** in the settings.
4. Choose the local folder from the LCM-LoRA model list.

<a id="useloramodels"></a>

## LoRA

1. Download a LoRA model (`.safetensors`) from [Civitai](https://civitai.com/) or [Hugging Face](https://huggingface.co/), for example [CuteCartoonRedmond](https://civitai.com/models/207984/cutecartoonredmond-15v-cute-cartoon-lora-for-liberteredmond-sd-15?modelVersionId=234192).
2. Place it in the `lora_models` folder.
3. Use LCM or LCM-LoRA mode.

<a id="usecontrolnet"></a>

## ControlNet

1. Download a model from [ControlNet-v1-1](https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors/tree/main). Use the medium size models (723 MB), for example [control_v11p_sd15_canny_fp16.safetensors](https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors/blob/main/control_v11p_sd15_canny_fp16.safetensors).
2. Place it in the `controlnet_models` folder.
3. Use LCM-LoRA mode.
