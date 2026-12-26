# Integrations

[← Back to README](../Readme.md)

- [REST API](#apisupport)
- [MCP server](#mcpsupport)
- [Open WebUI](#openwebuisupport)
- [ComfyUI](#comfyuisupport)
- [GIMP](#gimpplugin)

To run the `python` commands on this page, first [activate the virtual environment](../Readme.md#command-line).

<a id="apisupport"></a>

## REST API

To start the API server, run `start-webserver.bat` on Windows or `./start-webserver.sh` on Linux and macOS. You can also start it from the command line:

```bash
python src/app.py --api
```

The API documentation is then available at <http://localhost:8000/api/docs>.

![FastSD CPU API documentation](images/fastsdcpu-api.png)

| Method | Endpoint        | Description                                     |
| ------ | --------------- | ----------------------------------------------- |
| GET    | `/api/info`     | Get the system information                      |
| GET    | `/api/config`   | Get the configuration                           |
| GET    | `/api/models`   | List the available models                       |
| POST   | `/api/generate` | Generate images (text to image, image to image) |

A minimal `POST /api/generate` request body:

```json
{
  "prompt": "a cute cat",
  "use_openvino": true
}
```

The generated images are JPEG images, encoded as base64 strings. For image to image, encode the input image as a base64 string too.

<a id="mcpsupport"></a>

## MCP server

FastSD CPU has an [MCP (Model Context Protocol)](https://modelcontextprotocol.io/introduction) server for AI apps that support MCP, such as [Claude desktop](https://claude.ai/download).

To start the MCP server, run `start-mcpserver.bat` on Windows or `./start-mcpserver.sh` on Linux and macOS. You can also start it from the command line:

```bash
python src/app.py --mcp
```

The MCP server runs at <http://127.0.0.1:8000/mcp>.

### Connect Claude desktop

1. Install [Node.js](https://nodejs.org), which provides the `npx` command.
2. In Claude desktop, open **File > Settings > Developer > Edit Config**.
3. Add this configuration:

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

4. Start the FastSD CPU MCP server and restart Claude desktop.
5. Try a prompt such as "create image of a cat".

Claude desktop generating an image on an Intel AI PC NPU with the FastSD CPU MCP server:

![Claude desktop using the FastSD CPU MCP server](images/fastsdcpu_claude.jpg)

<a id="openwebuisupport"></a>

## Open WebUI

FastSD CPU works with [Open WebUI](https://github.com/open-webui/open-webui) for local image generation with an LLM and tool calling.

1. Start the FastSD CPU [MCP server](#mcpsupport).
2. In the Open WebUI settings, update the server URL as shown below.

   ![Open WebUI settings](images/openwebui-settings.png)

3. In the chat controls, set **Function Calling** to **Native**.
4. Generate an image with a text prompt. This demo uses the Qwen 2.5 7B model:

   ![Image generation in Open WebUI](images/openwebui-fastsd.jpg)

> [!NOTE]
> This integration uses OpenAPI, not the MCP protocol directly.

<a id="comfyuisupport"></a>

## ComfyUI

Use the [ComfyUI-FastSDCPU](https://github.com/rupeshs/ComfyUI-FastSDCPU) node to run FastSD CPU in ComfyUI. For the setup, follow the [step by step guide](https://nolowiz.com/how-to-use-comfyui-with-fastsdcpu-and-openvino/).

To use the NPU, set the environment variable `DEVICE=NPU` and choose `rupeshs/sd15-lcm-square-openvino-int8` as the OpenVINO model.

![ComfyUI OpenVINO text to image workflow](images/comfyui-workflow.png)

<a id="gimpplugin"></a>

## GIMP

The FastSD engine is part of [Intel's OpenVINO™ AI Plugins for GIMP](https://github.com/intel/openvino-ai-plugins-gimp), and supports the CPU, GPU and NPU. For more details, see the [plugin readme](https://github.com/intel/openvino-ai-plugins-gimp?tab=readme-ov-file#fastsd-plugin).

Thanks to Intel for access to the Intel® Tiber™ AI Cloud to develop and test with the latest AI PC (Intel Core Ultra Series 2).
