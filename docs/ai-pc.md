# Intel AI PC

[← Back to README](../Readme.md)

<a id="ai-pc-support"></a>

FastSD CPU supports AI PCs with Intel® Core™ Ultra processors, and uses OpenVINO to run on the CPU, GPU and NPU. To learn more, see [AI PC and OpenVINO](https://nolowiz.com/ai-pc-and-openvino-quick-and-simple-guide/).

The `DEVICE` environment variable selects the device. It is read when the app starts, so set it before you start FastSD CPU, in the same terminal.

## GPU

On Windows (Command Prompt):

```bat
set DEVICE=GPU
start-webui.bat
```

On Linux:

```bash
export DEVICE=GPU
./start-webui.sh
```

FastSD CPU benchmark on an AI PC GPU:

![FastSD CPU benchmark on an Intel Arc GPU](images/ARCGPU.png)

## NPU

The NPU (Neural Processing Unit) in Intel Core Ultra processors gives power efficient inference. FastSD CPU is tested with the NPUs of these processors:

- Intel Core Ultra Series 1 (Meteor Lake)
- Intel Core Ultra Series 2 (Lunar Lake)

The supported NPU model is [rupeshs/sd15-lcm-square-openvino-int8](https://huggingface.co/rupeshs/sd15-lcm-square-openvino-int8). It works with text to image, image to image and image variations.

To run it on the NPU:

1. Make sure that you have the latest NPU driver.
2. Set the device and start the Web UI:

   ```bat
   set DEVICE=NPU
   start-webui.bat
   ```

3. Select the **LCM-OpenVINO** mode.
4. Open the **Models** tab and choose `rupeshs/sd15-lcm-square-openvino-int8` from the **LCM OpenVINO model** list.

With `DEVICE=NPU`, the text encoder, UNet and VAE all run on the NPU.

> [!NOTE]
> The Tiny AutoEncoder does not work in NPU mode.

## Credits

Thanks to Intel for the AI PC dev kit and Tiber cloud access to test FastSD CPU, and special thanks to [Pooja Baraskar](https://github.com/Pooja-B) and [Dmitriy Pastushenkov](https://github.com/DimaPastushenkov).
