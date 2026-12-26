# Image editing

[← Back to README](../Readme.md)

<a id="image-edit"></a>

FastSD CPU edits images from a text instruction, using one or more input images.

## Supported models

Image editing works in LCM-OpenVINO mode with these models:

| Model | OpenVINO model | Steps | Text to image | Notes |
| ----- | -------------- | ----- | ------------- | ----- |
| FLUX.2 klein 4B | [rupeshs/flux2-klein-4b-int4-ov](https://huggingface.co/rupeshs/flux2-klein-4b-int4-ov) | 3 to 4 | Yes | - |
| FLUX.3 Image Klein | [rupeshs/flux3-image-klein-int4-ov](https://huggingface.co/rupeshs/flux3-image-klein-int4-ov) | 2 to 4 | Yes | [Notes](openvino.md#flux3-openvino) |
| Fibo 2.0 Edit Turbo | [rupeshs/fibo2-edit-turbo-int4-ov](https://huggingface.co/rupeshs/fibo2-edit-turbo-int4-ov) | 4 | No | Non-commercial, [notes](openvino.md#fibo2-openvino) |
| Qwen-Image 2.1 DMD2 | [rupeshs/qwen-image-2.1-dmd2-2step-ov-int4](https://huggingface.co/rupeshs/qwen-image-2.1-dmd2-2step-ov-int4) | 2 | Yes | Non-commercial, [notes](openvino.md#qwen-image-openvino) |

## Edit an image

1. Start the Web UI and select the **LCM-OpenVINO** mode.
2. Open the **Models** tab and choose one of the models above from the **LCM OpenVINO model** list.
3. Open the **Generation Settings** tab and set the inference steps for the model.
4. Open the **Edit Image** tab and add your image.
5. Describe the edit or select a [prompt preset](#prompt-presets), then click **Generate**.

## Use multiple images

You can combine up to 10 images, or up to 5 with Fibo 2.0. Refer to them in upload order as *image 1*, *image 2* and so on, for example:

> Dress the person in image 1 with the outfit from image 2

The first image sets the aspect ratio of the output. Each extra image makes generation slower.

## Prompt presets

The **Edit Image** tab has prompt presets for common edits, including:

- Restore old photo
- Restore old photo and colorize
- Colorize photo
- Enhance photo
- Professional headshot

**Restore old photo**

![Old photo restored with the prompt preset](images/fastsd-image-restoration.png)

**Restore old photo and colorize**

![Old photo restored and colorized with the prompt preset](images/fastsd-restore-and-colorize.png)
