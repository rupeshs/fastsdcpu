from concurrent.futures import ThreadPoolExecutor
from typing import Any

import gradio as gr

from backend.models.lcmdiffusion_setting import DiffusionTask
from constants import DEVICE
from frontend.utils import is_reshape_required
from frontend.webui.errors import show_error
from models.interface_types import InterfaceType
from state import get_context, get_edit_image_prompts, get_settings

app_settings = get_settings()
image_edit_prompts = get_edit_image_prompts()
display_to_key = {
    prompt_config["display_name"]: prompt_key
    for prompt_key, prompt_config in image_edit_prompts.items()
}

previous_width = 0
previous_height = 0
previous_model_id = ""
previous_num_of_images = 0


def get_gallery_images(gallery_items) -> list:
    """The PIL images of the upload gallery, whose items are (image, caption) pairs."""
    images = []
    for item in gallery_items or []:
        image = item[0] if isinstance(item, (list, tuple)) else item
        if image is not None:
            images.append(image)
    return images


def edit_image(
    prompt,
    gallery_items,
) -> Any:
    context = get_context(InterfaceType.WEBUI)
    global \
        previous_height, \
        previous_width, \
        previous_model_id, \
        previous_num_of_images, \
        app_settings

    app_settings.settings.lcm_diffusion_setting.prompt = prompt
    app_settings.settings.lcm_diffusion_setting.negative_prompt = ""
    init_images = get_gallery_images(gallery_items)
    if not init_images:
        show_error("Please upload at least one image to edit")
        return None
    print(f"Editing with {len(init_images)} input image(s)")
    app_settings.settings.lcm_diffusion_setting.init_image = init_images

    app_settings.settings.lcm_diffusion_setting.diffusion_task = (
        DiffusionTask.edit_image.value
    )
    model_id = app_settings.settings.lcm_diffusion_setting.openvino_lcm_model_id
    reshape = False
    image_width = app_settings.settings.lcm_diffusion_setting.image_width
    image_height = app_settings.settings.lcm_diffusion_setting.image_height
    num_images = app_settings.settings.lcm_diffusion_setting.number_of_images
    if app_settings.settings.lcm_diffusion_setting.use_openvino:
        reshape = is_reshape_required(
            previous_width,
            image_width,
            previous_height,
            image_height,
            previous_model_id,
            model_id,
            previous_num_of_images,
            num_images,
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            context.generate_text_to_image,
            app_settings.settings,
            reshape,
            DEVICE,
        )
        images = future.result()
        if images:
            context.save_images(
                images,
                app_settings.settings,
            )
        else:
            show_error(context.error)

    previous_width = image_width
    previous_height = image_height
    previous_model_id = model_id
    previous_num_of_images = num_images
    return images


def update_prompt(selected_prompt):
    prompt = image_edit_prompts.get(display_to_key[selected_prompt]).get("prompt", "")
    return prompt


def get_edit_prompts_presets():
    preset_names = [value["display_name"] for _, value in image_edit_prompts.items()]
    return preset_names


def get_edit_image_ui() -> None:
    with gr.Blocks():
        with gr.Row():
            with gr.Column():
                input_images = gr.Gallery(
                    label="Images",
                    type="pil",
                    interactive=True,
                    file_types=["image"],
                    columns=3,
                    height=320,
                    object_fit="contain",
                )
                gr.Markdown(
                    "Add one or more images. Refer to them in upload order as *image 1*, *image 2*, "
                    "e.g. *Dress the person in image 1 with the outfit from image 2*."
                )
                with gr.Row():
                    prompt = gr.Textbox(
                        show_label=False,
                        lines=3,
                        placeholder="Describe the edits you want to make to the image",
                        container=False,
                    )

                    generate_btn = gr.Button(
                        "Generate",
                        elem_id="generate_button",
                        scale=0,
                    )
                default_prompt = gr.Dropdown(
                    label="Select edit prompt preset",
                    choices=get_edit_prompts_presets(),
                    value="None",
                    interactive=True,
                )

                input_params = [
                    prompt,
                    input_images,
                ]
                default_prompt.change(
                    fn=update_prompt,
                    inputs=default_prompt,
                    outputs=prompt,
                )

            with gr.Column():
                output = gr.Gallery(
                    label="Generated images",
                    show_label=True,
                    elem_id="gallery",
                    columns=2,
                    height=512,
                )

    generate_btn.click(
        fn=edit_image,
        inputs=input_params,
        outputs=output,
    )
