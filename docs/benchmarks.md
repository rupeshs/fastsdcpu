# Benchmarks

[← Back to README](../Readme.md)

<a id="fast-inference-benchmarks"></a>

All results on this page were measured on an Intel Core i7-12700. TAESD and TAESDXL are the [Tiny AutoEncoders](openvino.md#openvino-taesd) for SD and SDXL models.

## 1 step models

### SDXS-512-0.9

512 x 512, 1 step. This is the fastest model.

| Pipeline         | Latency    |
| ---------------- | ---------- |
| PyTorch          | 4.8 s      |
| OpenVINO         | 3.8 s      |
| OpenVINO + TAESD | **0.82 s** |

> [!NOTE]
> SDXS-512-0.9 is an experimental model and supports text to image only.

### SD Turbo

512 x 512, 1 step.

| Pipeline         | Latency |
| ---------------- | ------- |
| PyTorch          | 7.8 s   |
| OpenVINO         | 5 s     |
| OpenVINO + TAESD | 1.7 s   |

### SDXL Turbo

512 x 512, 1 step.

| Pipeline           | Latency |
| ------------------ | ------- |
| PyTorch            | 10 s    |
| OpenVINO           | 5.6 s   |
| OpenVINO + TAESDXL | 2.5 s   |

> [!NOTE]
> SD Turbo and [SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo) use Adversarial Diffusion Distillation (ADD) and are intended for research use only.

### Hyper-SD SDXL

768 x 768, 1 step.

| Pipeline           | Latency |
| ------------------ | ------- |
| PyTorch            | 19 s    |
| OpenVINO           | 13 s    |
| OpenVINO + TAESDXL | 6.3 s   |

Models:

- LCM mode - [rupeshs/hyper-sd-sdxl-1-step](https://huggingface.co/rupeshs/hyper-sd-sdxl-1-step)
- LCM-OpenVINO mode - [rupeshs/hyper-sd-sdxl-1-step-openvino-int8](https://huggingface.co/rupeshs/hyper-sd-sdxl-1-step-openvino-int8)

### Hyper-SD with Stable Diffusion 1.5

Hyper-SD also gives 1 step inference with SD 1.5. In LCM-LoRA mode, choose the base model `runwayml/stable-diffusion-v1-5` and the LCM-LoRA model `rupeshs/hypersd-sd1-5-1-step-lora`.

## 2 to 3 step models

### SDXL Lightning

768 x 768, 2 steps.

| Pipeline           | Latency |
| ------------------ | ------- |
| PyTorch            | 18 s    |
| OpenVINO           | 12 s    |
| OpenVINO + TAESDXL | 10 s    |

Models:

- LCM mode - [rupeshs/SDXL-Lightning-2steps](https://huggingface.co/rupeshs/SDXL-Lightning-2steps)
- LCM-OpenVINO mode - [rupeshs/SDXL-Lightning-2steps-openvino-int8](https://huggingface.co/rupeshs/SDXL-Lightning-2steps-openvino-int8)

### LCM-LoRA

LCM-LoRA mode supports fast inference in 2 to 3 steps, and works well with SD 1.5 models.

![2 step inference with LCM-LoRA](images/2steps-inference.jpg)

### FLUX.1 schnell

512 x 512, 3 steps.

| Pipeline | Latency    |
| -------- | ---------- |
| OpenVINO | 4 min 30 s |

This was measured with the int4 model [rupeshs/FLUX.1-schnell-openvino-int4](https://huggingface.co/rupeshs/FLUX.1-schnell-openvino-int4). The [default model list](openvino.md#openvino-models) now has [OpenVINO/FLUX.1-schnell-int4-ov](https://huggingface.co/OpenVINO/FLUX.1-schnell-int4-ov).

![FLUX.1 schnell with OpenVINO](images/fastsdcpu_flux_on_cpu.png)

> [!NOTE]
> FLUX.1 schnell supports text to image only, runs in LCM-OpenVINO mode and needs around 30 GB of system RAM for a 512 x 512 image.

## Run the benchmarks

On Windows, run one of these batch files:

- `benchmark.bat` - PyTorch
- `benchmark-openvino.bat` - OpenVINO

You can also use the `-b` option on the [command line](../Readme.md#command-line):

```bash
# PyTorch
python src/app.py -b

# OpenVINO
python src/app.py -b --use_openvino --openvino_lcm_model_id "rupeshs/sd-turbo-openvino"
```
