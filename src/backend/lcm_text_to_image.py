import gc
import re
from math import ceil, sqrt
from pathlib import Path
from typing import Any, List
import random

import numpy as np
import torch
from backend.device import is_openvino_device
from backend.lora import reset_active_lora_weights
from backend.controlnet import (
    update_controlnet_arguments,
    get_controlnet_pipeline,
)
from backend.models.lcmdiffusion_setting import (
    DiffusionTask,
    LCMDiffusionSetting,
    LCMLora,
)
from backend.openvino.pipelines import (
    get_fibo2_edit_pipeline,
    get_flux3_image_klein_pipeline,
    get_ov_image_to_image_pipeline,
    get_ov_text_to_image_pipeline,
    ov_load_tiny_autoencoder,
    get_ov_diffusion_pipeline,
    get_flux_klein_pipeline,
    get_iris_pipeline,
    get_qwen_image_pipeline,
)
from backend.pipelines.lcm import (
    get_image_to_image_pipeline,
    get_lcm_model_pipeline,
    load_taesd,
)
from backend.pipelines.lcm_lora import get_lcm_lora_pipeline
from constants import DEVICE, GGUF_THREADS
from diffusers import LCMScheduler, ZImagePipeline
from image_ops import resize_pil_image
from backend.openvino.ov_hc_stablediffusion_pipeline import OvHcLatentConsistency
from backend.gguf.gguf_diffusion import (
    GGUFDiffusion,
    ModelConfig,
    Txt2ImgConfig,
    SampleMethod,
)
from backend.utils import get_image_edit_dimensions
from paths import get_app_path
from pprint import pprint

try:
    # support for token merging; keeping it optional for now
    import tomesd
except ImportError:
    print("tomesd library unavailable; disabling token merging support")
    tomesd = None


class LCMTextToImage:
    def __init__(
        self,
        device: str = "cpu",
    ) -> None:
        self.pipeline = None
        self.txt2img_pipeline = None
        self.img2img_pipeline = None
        self.controlnet_pipeline = None
        self.controlnet_img2img_pipeline = None
        self.use_openvino = False
        self.device = ""
        self.previous_model_id = None
        self.previous_use_tae_sd = False
        self.previous_use_lcm_lora = False
        self.previous_ov_model_id = ""
        self.previous_token_merging = 0.0
        self.previous_safety_checker = False
        self.previous_use_openvino = False
        self.img_to_img_pipeline = None
        self.is_openvino_init = False
        self.previous_lora = None
        self.task_type = DiffusionTask.text_to_image
        self.previous_use_gguf_model = False
        self.previous_gguf_model = None
        self.torch_data_type = (
            torch.float32 if is_openvino_device() or DEVICE == "mps" else torch.float16
        )
        self.ov_model_id = None
        print(f"Torch datatype : {self.torch_data_type}")

    def _pipeline_to_device(self):
        print(f"Pipeline device : {DEVICE}")
        print(f"Pipeline dtype : {self.torch_data_type}")
        self.pipeline.to(
            torch_device=DEVICE,
            torch_dtype=self.torch_data_type,
        )

    def _add_freeu(self):
        pipeline_class = self.pipeline.__class__.__name__
        if isinstance(self.pipeline.scheduler, LCMScheduler):
            if pipeline_class == "StableDiffusionPipeline":
                print("Add FreeU - SD")
                self.pipeline.enable_freeu(
                    s1=0.9,
                    s2=0.2,
                    b1=1.2,
                    b2=1.4,
                )
            elif pipeline_class == "StableDiffusionXLPipeline":
                print("Add FreeU - SDXL")
                self.pipeline.enable_freeu(
                    s1=0.6,
                    s2=0.4,
                    b1=1.1,
                    b2=1.2,
                )

    def _enable_vae_tiling(self):
        self.pipeline.vae.enable_tiling()

    def _update_lcm_scheduler_params(self):
        if isinstance(self.pipeline.scheduler, LCMScheduler):
            self.pipeline.scheduler = LCMScheduler.from_config(
                self.pipeline.scheduler.config,
                beta_start=0.001,
                beta_end=0.01,
            )

    def _ov_model_name(self) -> str:
        """The OpenVINO model's repo or folder name, lower case. Model types are detected
        from it, not from the full local path, whose parent folders may contain other model names."""
        return Path(self.ov_model_id).name.lower()

    def _is_hetero_pipeline(self) -> bool:
        return "square" in self._ov_model_name()

    def _load_ov_hetero_pipeline(self):
        print("Loading Heterogeneous Compute pipeline")
        if DEVICE.upper() == "NPU":
            device = ["NPU", "NPU", "NPU"]
            self.pipeline = OvHcLatentConsistency(self.ov_model_id, device)
        else:
            self.pipeline = OvHcLatentConsistency(self.ov_model_id)

    def _generate_images_hetero_compute(
        self,
        lcm_diffusion_setting: LCMDiffusionSetting,
    ):
        print("Using OpenVINO ")
        if lcm_diffusion_setting.diffusion_task == DiffusionTask.text_to_image.value:
            return [
                self.pipeline.generate(
                    prompt=lcm_diffusion_setting.prompt,
                    neg_prompt=lcm_diffusion_setting.negative_prompt,
                    init_image=None,
                    strength=1.0,
                    num_inference_steps=lcm_diffusion_setting.inference_steps,
                )
            ]
        else:
            return [
                self.pipeline.generate(
                    prompt=lcm_diffusion_setting.prompt,
                    neg_prompt=lcm_diffusion_setting.negative_prompt,
                    init_image=lcm_diffusion_setting.init_image,
                    strength=lcm_diffusion_setting.strength,
                    num_inference_steps=lcm_diffusion_setting.inference_steps,
                )
            ]

    def _is_valid_mode(
        self,
        modes: List,
    ) -> bool:
        return modes.count(True) == 1 or modes.count(False) == 3

    def _validate_mode(
        self,
        modes: List,
    ) -> None:
        if not self._is_valid_mode(modes):
            raise ValueError("Invalid mode,delete configs/settings.yaml and retry!")

    def _is_sana_model(self) -> bool:
        return "sana" in self._ov_model_name()

    def _is_iris_model(self) -> bool:
        return "iris" in self._ov_model_name()

    def _is_flux_klein_model(self) -> bool:
        return "flux2-klein" in self._ov_model_name()

    def _is_flux3_klein_model(self) -> bool:
        return "flux3" in self._ov_model_name()

    def _is_fibo2_model(self) -> bool:
        return "fibo2" in self._ov_model_name()

    def _is_qwen_image_model(self) -> bool:
        model_id = self._ov_model_name()
        return "qwen-image" in model_id or "qwen_image" in model_id

    @staticmethod
    def _get_edit_images(lcm_diffusion_setting: LCMDiffusionSetting) -> list:
        """The images to edit: init_image holds one image or a list of them."""
        init_image = lcm_diffusion_setting.init_image
        if isinstance(init_image, (list, tuple)):
            return [image for image in init_image if image is not None]
        return [init_image] if init_image is not None else []

    @staticmethod
    def _get_fibo2_edit_prompt(prompt: str, num_images: int) -> str:
        """The prompt with "image 1" written as "<image_1>", the way Fibo 2.0 refers to one of several images.
        A JSON prompt is returned as it is."""
        if num_images < 2 or prompt.lstrip().startswith("{"):
            return prompt

        def to_reference(match: re.Match) -> str:
            number = int(match.group(1))
            return f"<image_{number}>" if 1 <= number <= num_images else match.group(0)

        return re.sub(
            r"(?<![<\w])image\s*(\d+)\b", to_reference, prompt, flags=re.IGNORECASE
        )

    def _max_edit_images(self) -> int:
        return 5 if self._is_fibo2_model() else 10

    def _do_validations(self, lcm_diffusion_setting: LCMDiffusionSetting) -> None:
        modes = [
            lcm_diffusion_setting.use_gguf_model,
            lcm_diffusion_setting.use_openvino,
            lcm_diffusion_setting.use_lcm_lora,
        ]
        self._validate_mode(modes)

        if self._is_iris_model() and lcm_diffusion_setting.use_openvino:
            if lcm_diffusion_setting.negative_prompt:
                raise ValueError(
                    "Negative prompt is not supported for Iris model in OpenVINO mode."
                )
            if lcm_diffusion_setting.use_tiny_auto_encoder:
                raise ValueError(
                    "Tiny AutoEncoder is not supported for Iris model in OpenVINO mode."
                )
        if (
            self._is_flux_klein_model() or self._is_flux3_klein_model()
        ) and lcm_diffusion_setting.use_openvino:
            if lcm_diffusion_setting.negative_prompt:
                raise ValueError(
                    "Negative prompt is not supported for Flux Klein model in OpenVINO mode."
                )
            if lcm_diffusion_setting.use_tiny_auto_encoder:
                raise ValueError(
                    "Tiny AutoEncoder is not supported for Flux Klein model in OpenVINO mode."
                )

        if self._is_fibo2_model() and lcm_diffusion_setting.use_openvino:
            if lcm_diffusion_setting.diffusion_task != DiffusionTask.edit_image.value:
                raise ValueError(
                    "Fibo 2.0 Edit Turbo model supports only image editing in OpenVINO mode."
                )
            if lcm_diffusion_setting.use_tiny_auto_encoder:
                raise ValueError(
                    "Tiny AutoEncoder is not supported for Fibo 2.0 model in OpenVINO mode."
                )

        if self._is_qwen_image_model() and lcm_diffusion_setting.use_openvino:
            if lcm_diffusion_setting.diffusion_task not in (
                DiffusionTask.text_to_image.value,
                DiffusionTask.edit_image.value,
            ):
                raise ValueError(
                    "Qwen-Image model supports only text to image and image editing in OpenVINO mode."
                )
            if lcm_diffusion_setting.negative_prompt:
                raise ValueError(
                    "Negative prompt is not supported for Qwen-Image model in OpenVINO mode."
                )
            if lcm_diffusion_setting.use_tiny_auto_encoder:
                raise ValueError(
                    "Tiny AutoEncoder is not supported for Qwen-Image model in OpenVINO mode."
                )

        if lcm_diffusion_setting.diffusion_task == DiffusionTask.edit_image.value:
            if not lcm_diffusion_setting.use_openvino or not (
                self._is_flux_klein_model()
                or self._is_flux3_klein_model()
                or self._is_fibo2_model()
                or self._is_qwen_image_model()
            ):
                raise ValueError(
                    "Image editing only supported with Flux Klein, Fibo 2.0 or Qwen-Image models in OpenVINO mode"
                )
            if lcm_diffusion_setting.negative_prompt:
                raise ValueError(
                    "Negative prompt is not supported for Flux2 Klein model in OpenVINO mode."
                )
            num_edit_images = len(self._get_edit_images(lcm_diffusion_setting))
            if num_edit_images == 0:
                raise ValueError("Please provide an image to edit.")
            max_edit_images = self._max_edit_images()
            if num_edit_images > max_edit_images:
                raise ValueError(
                    f"This model can edit at most {max_edit_images} images at once, not {num_edit_images}."
                )

        if (
            lcm_diffusion_setting.diffusion_task == DiffusionTask.image_to_image.value
            and lcm_diffusion_setting.use_openvino
            and (self._is_flux_klein_model() or self._is_flux3_klein_model())
        ):
            raise ValueError(
                "Image to image generation is not supported with Flux2 Klein model in OpenVINO mode."
            )

    def init(
        self,
        device: str = "cpu",
        lcm_diffusion_setting: LCMDiffusionSetting = LCMDiffusionSetting(),
    ) -> None:
        # Mode validation either LCM LoRA or OpenVINO or GGUF
        self.ov_model_id = (
            lcm_diffusion_setting.openvino_lcm_model_id
            if lcm_diffusion_setting.use_openvino
            else ""
        )
        self._do_validations(lcm_diffusion_setting)

        self.device = device
        self.use_openvino = lcm_diffusion_setting.use_openvino
        model_id = lcm_diffusion_setting.lcm_model_id
        use_local_model = lcm_diffusion_setting.use_offline_model
        use_tiny_auto_encoder = lcm_diffusion_setting.use_tiny_auto_encoder
        use_lora = lcm_diffusion_setting.use_lcm_lora
        lcm_lora: LCMLora = lcm_diffusion_setting.lcm_lora
        token_merging = lcm_diffusion_setting.token_merging

        if lcm_diffusion_setting.diffusion_task == DiffusionTask.image_to_image.value:
            lcm_diffusion_setting.init_image = resize_pil_image(
                lcm_diffusion_setting.init_image,
                lcm_diffusion_setting.image_width,
                lcm_diffusion_setting.image_height,
            )
        if lcm_diffusion_setting.diffusion_task == DiffusionTask.edit_image.value:
            edit_images = self._get_edit_images(lcm_diffusion_setting)
            if not self._is_fibo2_model() and not self._is_qwen_image_model():
                # Fibo 2.0 and Qwen-Image resize the original images to the size they need themselves
                max_size = max(
                    lcm_diffusion_setting.image_width,
                    lcm_diffusion_setting.image_height,
                )
                resized_images = []
                for image in edit_images:
                    new_width, new_height = get_image_edit_dimensions(image, max_size)
                    resized_images.append(
                        resize_pil_image(image, new_width, new_height)
                    )
                edit_images = resized_images
            lcm_diffusion_setting.init_image = edit_images

        # Reset current pipeline references to allow the garbage
        # collector to correctly free the pipeline when necessary
        if self.txt2img_pipeline:  # In LCM or LCM-LoRA modes
            self.pipeline = self.txt2img_pipeline
            self.img_to_img_pipeline = self.img2img_pipeline
            # Regenerate the ControlNet pipelines if the variable
            # lcm_diffusion_setting.rebuild_controlnet_pipeline is set,
            # this is done here because rebuilding the ControlNet pipelines
            # doesn't necessarily implies a full pipeline rebuild.
            if lcm_diffusion_setting.rebuild_controlnet_pipeline:
                if self.controlnet_pipeline:
                    del self.controlnet_pipeline
                    self.controlnet_pipeline = None
                if self.controlnet_img2img_pipeline:
                    del self.controlnet_img2img_pipeline
                    self.controlnet_img2img_pipeline = None
                gc.collect()
                self.controlnet_pipeline = get_controlnet_pipeline(
                    self.txt2img_pipeline,
                    lcm_diffusion_setting,
                    DiffusionTask.text_to_image,
                )
                self.controlnet_img2img_pipeline = get_controlnet_pipeline(
                    self.txt2img_pipeline,
                    lcm_diffusion_setting,
                    DiffusionTask.image_to_image,
                )
                lcm_diffusion_setting.rebuild_controlnet_pipeline = False

        if (
            self.pipeline is None
            or self.previous_model_id != model_id
            or self.previous_use_tae_sd != use_tiny_auto_encoder
            or self.previous_lcm_lora_base_id != lcm_lora.base_model_id
            or self.previous_lcm_lora_id != lcm_lora.lcm_lora_id
            or self.previous_use_lcm_lora != use_lora
            or self.previous_ov_model_id != self.ov_model_id
            or self.previous_token_merging != token_merging
            or self.previous_safety_checker != lcm_diffusion_setting.use_safety_checker
            or self.previous_use_openvino != lcm_diffusion_setting.use_openvino
            or self.previous_use_gguf_model != lcm_diffusion_setting.use_gguf_model
            or self.previous_gguf_model != lcm_diffusion_setting.gguf_model
            or (
                self.use_openvino
                and (
                    self.previous_task_type != lcm_diffusion_setting.diffusion_task
                    or self.previous_lora != lcm_diffusion_setting.lora
                )
            )
            or lcm_diffusion_setting.rebuild_pipeline
        ):
            if self.use_openvino and is_openvino_device():
                if self.pipeline:
                    del self.pipeline
                    self.pipeline = None
                    gc.collect()
                # Drop the LCM / LCM-LoRA mode pipelines, otherwise generate() swaps
                # txt2img_pipeline back into self.pipeline instead of the OpenVINO one
                self.txt2img_pipeline = None
                self.img2img_pipeline = None
                self.img_to_img_pipeline = None
                self.controlnet_pipeline = None
                self.controlnet_img2img_pipeline = None
                gc.collect()
                self.is_openvino_init = True
                if (
                    lcm_diffusion_setting.diffusion_task
                    == DiffusionTask.text_to_image.value
                    or lcm_diffusion_setting.diffusion_task
                    == DiffusionTask.edit_image.value
                ):
                    print(
                        f"***** Init Text to image (OpenVINO) - {self.ov_model_id} *****"
                    )
                    if self._is_fibo2_model():
                        print("Loading OpenVINO Fibo 2.0 Edit pipeline")
                        self.pipeline = get_fibo2_edit_pipeline(
                            self.ov_model_id,
                            use_local_model,
                        )
                    elif self._is_qwen_image_model():
                        print("Loading OpenVINO Qwen-Image pipeline")
                        self.pipeline = get_qwen_image_pipeline(
                            self.ov_model_id,
                            use_local_model,
                        )
                    elif "flux" in self._ov_model_name() or self._is_sana_model():
                        if self._is_flux_klein_model() or self._is_flux3_klein_model():
                            if "flux3" in self._ov_model_name():
                                print("Loading OpenVINO Flux3 image Klein pipeline")
                                self.pipeline = get_flux3_image_klein_pipeline(
                                    self.ov_model_id,
                                    use_local_model,
                                )
                            else:
                                print("Loading OpenVINO Flux2 Klein pipeline")
                                self.pipeline = get_flux_klein_pipeline(
                                    self.ov_model_id,
                                    use_local_model,
                                )
                        else:
                            if self._is_sana_model():
                                print("Loading OpenVINO SANA Sprint pipeline")
                            else:
                                print("Loading OpenVINO Flux pipeline")
                            self.pipeline = get_ov_diffusion_pipeline(self.ov_model_id)
                    elif self._is_hetero_pipeline():
                        self._load_ov_hetero_pipeline()
                    elif self._is_iris_model():
                        print("Loading Iris model pipeline(No VAE)")
                        self.pipeline = get_iris_pipeline(
                            self.ov_model_id,
                            use_local_model,
                        )
                    else:
                        self.pipeline = get_ov_text_to_image_pipeline(
                            self.ov_model_id,
                            use_local_model,
                        )
                elif (
                    lcm_diffusion_setting.diffusion_task
                    == DiffusionTask.image_to_image.value
                ):
                    if not self.pipeline and self._is_hetero_pipeline():
                        self._load_ov_hetero_pipeline()
                    else:
                        print(
                            f"***** Image to image (OpenVINO) - {self.ov_model_id} *****"
                        )
                        self.pipeline = get_ov_image_to_image_pipeline(
                            self.ov_model_id,
                            use_local_model,
                        )
            elif lcm_diffusion_setting.use_gguf_model:
                model = lcm_diffusion_setting.gguf_model.diffusion_path
                print(f"***** Init Text to image (GGUF) - {model} *****")
                # if self.pipeline:
                #     self.pipeline.terminate()
                #     del self.pipeline
                #     self.pipeline = None
                self._init_gguf_diffusion(lcm_diffusion_setting)
            else:
                # Code for pipeline rebuild in LCM or LCM-LoRA modes
                reset_active_lora_weights()
                if self.txt2img_pipeline:  # In LCM or LCM-LoRA modes
                    self.pipeline = self.txt2img_pipeline
                    if self.txt2img_pipeline:
                        del self.txt2img_pipeline
                        self.txt2img_pipeline = None
                    if self.img2img_pipeline:
                        del self.img2img_pipeline
                        self.img2img_pipeline = None
                    if self.img_to_img_pipeline:
                        del self.img_to_img_pipeline
                        self.img_to_img_pipeline = None
                    if self.controlnet_pipeline:
                        del self.controlnet_pipeline
                        self.controlnet_pipeline = None
                    if self.controlnet_img2img_pipeline:
                        del self.controlnet_img2img_pipeline
                        self.controlnet_img2img_pipeline = None
                    del self.pipeline
                    self.pipeline = None
                    gc.collect()

                if use_lora:
                    print(
                        f"***** Init LCM-LoRA pipeline - {lcm_lora.base_model_id} *****"
                    )
                    self.pipeline = get_lcm_lora_pipeline(
                        lcm_lora.base_model_id,
                        lcm_lora.lcm_lora_id,
                        use_local_model,
                        torch_data_type=self.torch_data_type,
                    )

                else:
                    print(f"***** Init LCM Model pipeline - {model_id} *****")
                    extra_args = {}
                    self.pipeline = get_lcm_model_pipeline(
                        model_id,
                        use_local_model,
                        extra_args,
                    )

                # Prepare alternative generation pipelines using the newly
                # created pipeline from which all extra pipelines are derived
                self.txt2img_pipeline = self.pipeline
                self.img2img_pipeline = get_image_to_image_pipeline(self.pipeline)
                self.controlnet_pipeline = get_controlnet_pipeline(
                    self.pipeline,
                    lcm_diffusion_setting,
                    DiffusionTask.text_to_image,
                )
                self.controlnet_img2img_pipeline = get_controlnet_pipeline(
                    self.pipeline,
                    lcm_diffusion_setting,
                    DiffusionTask.image_to_image,
                )
                self.img_to_img_pipeline = self.img2img_pipeline

                if tomesd and token_merging > 0.001:
                    print(f"***** Token Merging: {token_merging} *****")
                    tomesd.apply_patch(self.pipeline, ratio=token_merging)
                    tomesd.apply_patch(self.img_to_img_pipeline, ratio=token_merging)

            if use_tiny_auto_encoder:
                if self.use_openvino and is_openvino_device():
                    if not self._is_sana_model():
                        print("Using Tiny AutoEncoder (OpenVINO)")
                        ov_load_tiny_autoencoder(
                            self.pipeline,
                            use_local_model,
                        )
                else:
                    print("Using Tiny Auto Encoder")
                    load_taesd(
                        self.pipeline,
                        use_local_model,
                        self.torch_data_type,
                    )
                    load_taesd(
                        self.img_to_img_pipeline,
                        use_local_model,
                        self.torch_data_type,
                    )

            if not self.use_openvino and not is_openvino_device():
                self._pipeline_to_device()

            if not self._is_hetero_pipeline():
                if (
                    lcm_diffusion_setting.diffusion_task
                    == DiffusionTask.image_to_image.value
                    and lcm_diffusion_setting.use_openvino
                ):
                    self.pipeline.scheduler = LCMScheduler.from_config(
                        self.pipeline.scheduler.config,
                    )
                else:
                    if (
                        not lcm_diffusion_setting.use_gguf_model
                        and lcm_diffusion_setting.diffusion_task
                        != DiffusionTask.edit_image.value
                    ):
                        self._update_lcm_scheduler_params()

            if use_lora:
                self._add_freeu()

            self.previous_model_id = model_id
            self.previous_ov_model_id = self.ov_model_id
            self.previous_use_tae_sd = use_tiny_auto_encoder
            self.previous_lcm_lora_base_id = lcm_lora.base_model_id
            self.previous_lcm_lora_id = lcm_lora.lcm_lora_id
            self.previous_use_lcm_lora = use_lora
            self.previous_token_merging = lcm_diffusion_setting.token_merging
            self.previous_safety_checker = lcm_diffusion_setting.use_safety_checker
            self.previous_use_openvino = lcm_diffusion_setting.use_openvino
            self.previous_task_type = lcm_diffusion_setting.diffusion_task
            self.previous_lora = lcm_diffusion_setting.lora.model_copy(deep=True)
            self.previous_use_gguf_model = lcm_diffusion_setting.use_gguf_model
            self.previous_gguf_model = lcm_diffusion_setting.gguf_model.model_copy(
                deep=True
            )
            lcm_diffusion_setting.rebuild_pipeline = False
            if (
                lcm_diffusion_setting.diffusion_task
                == DiffusionTask.text_to_image.value
            ):
                print(f"Pipeline : {self.pipeline}")
            elif (
                lcm_diffusion_setting.diffusion_task
                == DiffusionTask.image_to_image.value
            ):
                if self.use_openvino and is_openvino_device():
                    print(f"Pipeline : {self.pipeline}")
                else:
                    print(f"Pipeline : {self.img_to_img_pipeline}")
            if self.use_openvino:
                if lcm_diffusion_setting.lora.enabled:
                    print("Warning: Lora models not supported on OpenVINO mode")
            elif not lcm_diffusion_setting.use_gguf_model:
                try:
                    adapters = self.pipeline.get_active_adapters()
                    print(f"Active adapters : {adapters}")
                except:
                    print(f"No active adapters on selected pipeline")

    def _get_timesteps(self):
        time_steps = self.pipeline.scheduler.config.get("timesteps")
        time_steps_value = [int(time_steps)] if time_steps else None
        return time_steps_value

    def _compile_ov_pipeline(
        self,
        lcm_diffusion_setting,
    ):
        self.pipeline.reshape(
            batch_size=-1,
            height=lcm_diffusion_setting.image_height,
            width=lcm_diffusion_setting.image_width,
            num_images_per_prompt=lcm_diffusion_setting.number_of_images,
        )
        self.pipeline.compile()

    def generate(
        self,
        lcm_diffusion_setting: LCMDiffusionSetting,
        reshape: bool = False,
    ) -> Any:
        guidance_scale = lcm_diffusion_setting.guidance_scale
        img_to_img_inference_steps = lcm_diffusion_setting.inference_steps
        check_step_value = int(
            lcm_diffusion_setting.inference_steps * lcm_diffusion_setting.strength
        )
        if (
            lcm_diffusion_setting.diffusion_task == DiffusionTask.image_to_image.value
            and check_step_value < 1
        ):
            img_to_img_inference_steps = ceil(1 / lcm_diffusion_setting.strength)
            print(
                f"Strength: {lcm_diffusion_setting.strength},{img_to_img_inference_steps}"
            )

        # In LCM and LCM-LoRA modes, set the pipeline for the current
        # generation by setting self.pipeline and self.img_to_img_pipeline
        # to either the normal generation pipelines or the ControlNet
        # generation pipelines, depending on the user settings. Note that,
        # after generation, the pipelines are reset for compatibility with
        # other generation modes.
        if self.txt2img_pipeline:  # In LCM or LCM-LoRA modes
            self.pipeline = self.txt2img_pipeline
            self.img_to_img_pipeline = self.img2img_pipeline
            if (
                lcm_diffusion_setting.controlnet
                and lcm_diffusion_setting.controlnet.enabled
            ):
                if self.controlnet_pipeline != None:
                    self.pipeline = self.controlnet_pipeline
                if self.controlnet_img2img_pipeline != None:
                    self.img_to_img_pipeline = self.controlnet_img2img_pipeline
        pipeline_extra_args = {}

        if lcm_diffusion_setting.use_seed:
            cur_seed = lcm_diffusion_setting.seed
            # for multiple images with a fixed seed, use sequential seeds
            seeds = [
                (cur_seed + i) for i in range(lcm_diffusion_setting.number_of_images)
            ]
        else:
            seeds = [
                random.randint(0, 999999999)
                for i in range(lcm_diffusion_setting.number_of_images)
            ]

        if self.use_openvino:
            # no support for generators; try at least to ensure reproducible results for single images
            torch.manual_seed(seeds[0])
            if self._is_hetero_pipeline():
                torch.manual_seed(seeds[0])
                lcm_diffusion_setting.seed = seeds[0]
        else:
            pipeline_extra_args["generator"] = [
                torch.Generator(device=self.device).manual_seed(s) for s in seeds
            ]

        is_openvino_pipe = lcm_diffusion_setting.use_openvino and is_openvino_device()
        if is_openvino_pipe and not self._is_hetero_pipeline():
            print("Using OpenVINO generating image...")
            if self.is_openvino_init and self._is_sana_model():
                self._compile_ov_pipeline(lcm_diffusion_setting)

            if reshape and not self.is_openvino_init:
                print("Reshape and compile")
                self._compile_ov_pipeline(lcm_diffusion_setting)

            if self.is_openvino_init:
                self.is_openvino_init = False

        if is_openvino_pipe and self._is_hetero_pipeline():
            return self._generate_images_hetero_compute(lcm_diffusion_setting)
        elif lcm_diffusion_setting.use_gguf_model:
            return self._generate_images_gguf(lcm_diffusion_setting)

        if lcm_diffusion_setting.clip_skip > 1:
            # We follow the convention that "CLIP Skip == 2" means "skip
            # the last layer", so "CLIP Skip == 1" means "no skipping"
            pipeline_extra_args["clip_skip"] = lcm_diffusion_setting.clip_skip - 1

        if hasattr(self, "pipeline") and self.pipeline is not None:
            self.pipeline.safety_checker = None
        if (
            lcm_diffusion_setting.diffusion_task == DiffusionTask.image_to_image.value
            and not is_openvino_pipe
        ):
            self.img_to_img_pipeline.safety_checker = None

        if (
            not lcm_diffusion_setting.use_lcm_lora
            and not lcm_diffusion_setting.use_openvino
            and lcm_diffusion_setting.guidance_scale != 1.0
        ):
            print("Not using LCM-LoRA so setting guidance_scale 1.0")
            guidance_scale = 1.0

        controlnet_args = update_controlnet_arguments(lcm_diffusion_setting)
        if lcm_diffusion_setting.use_openvino:
            if (
                lcm_diffusion_setting.diffusion_task
                == DiffusionTask.text_to_image.value
            ):
                if self._is_sana_model():
                    result_images = self.pipeline(
                        prompt=lcm_diffusion_setting.prompt,
                        num_inference_steps=lcm_diffusion_setting.inference_steps,
                        guidance_scale=guidance_scale,
                        width=lcm_diffusion_setting.image_width,
                        height=lcm_diffusion_setting.image_height,
                        num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                    ).images
                elif self._is_flux_klein_model():
                    result_images = self.pipeline(
                        prompt=lcm_diffusion_setting.prompt,
                        num_inference_steps=lcm_diffusion_setting.inference_steps,
                        guidance_scale=guidance_scale,
                        width=lcm_diffusion_setting.image_width,
                        height=lcm_diffusion_setting.image_height,
                        num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                    ).images
                elif self._is_flux3_klein_model():
                    result_images = self.pipeline(
                        prompt=lcm_diffusion_setting.prompt,
                        num_inference_steps=lcm_diffusion_setting.inference_steps,
                        width=lcm_diffusion_setting.image_width,
                        height=lcm_diffusion_setting.image_height,
                        num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                        generator=seeds,
                    ).images
                elif self._is_qwen_image_model():
                    result_images = self.pipeline(
                        prompt=lcm_diffusion_setting.prompt,
                        num_inference_steps=lcm_diffusion_setting.inference_steps,
                        width=lcm_diffusion_setting.image_width,
                        height=lcm_diffusion_setting.image_height,
                        num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                        generator=seeds,
                    ).images
                elif self._is_iris_model():
                    result_images = self.pipeline(
                        prompt=lcm_diffusion_setting.prompt,
                        num_inference_steps=lcm_diffusion_setting.inference_steps,
                        width=lcm_diffusion_setting.image_width,
                        height=lcm_diffusion_setting.image_height,
                        num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                        generator=seeds,
                    ).images
                else:
                    result_images = self.pipeline(
                        prompt=lcm_diffusion_setting.prompt,
                        negative_prompt=lcm_diffusion_setting.negative_prompt,
                        num_inference_steps=lcm_diffusion_setting.inference_steps,
                        guidance_scale=guidance_scale,
                        width=lcm_diffusion_setting.image_width,
                        height=lcm_diffusion_setting.image_height,
                        num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                    ).images
            elif (
                lcm_diffusion_setting.diffusion_task
                == DiffusionTask.image_to_image.value
            ):
                result_images = self.pipeline(
                    image=lcm_diffusion_setting.init_image,
                    strength=lcm_diffusion_setting.strength,
                    prompt=lcm_diffusion_setting.prompt,
                    negative_prompt=lcm_diffusion_setting.negative_prompt,
                    num_inference_steps=img_to_img_inference_steps * 3,
                    guidance_scale=guidance_scale,
                    num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                ).images
            if lcm_diffusion_setting.diffusion_task == DiffusionTask.edit_image.value:
                edit_images = self._get_edit_images(lcm_diffusion_setting)
                edit_prompt = lcm_diffusion_setting.prompt
                edit_args = {}
                if self._is_flux3_klein_model():
                    edit_args = {"generator": seeds}
                elif self._is_fibo2_model():
                    edit_prompt = self._get_fibo2_edit_prompt(
                        edit_prompt, len(edit_images)
                    )
                    # The output keeps the image's aspect ratio, at about the area of the image size setting
                    edit_args = {
                        "generator": seeds,
                        "area": lcm_diffusion_setting.image_width
                        * lcm_diffusion_setting.image_height,
                    }
                elif self._is_qwen_image_model():
                    # The output keeps the image's aspect ratio, at about the area of the image size setting
                    output_resolution = round(
                        sqrt(
                            lcm_diffusion_setting.image_width
                            * lcm_diffusion_setting.image_height
                        )
                    )
                    edit_args = {
                        "generator": seeds,
                        "output_resolution": output_resolution,
                    }
                    if len(edit_images) > 1:
                        # Qwen-Image sizes the output from the last image; use the first, as the other models do
                        from backend.openvino.ov_qwen_image_pipeline import (
                            prepare_reference,
                        )

                        width, height = prepare_reference(
                            edit_images[0], output_resolution
                        ).size
                        edit_args["width"] = width
                        edit_args["height"] = height
                result_images = self.pipeline(
                    image=edit_images,
                    prompt=edit_prompt,
                    num_inference_steps=lcm_diffusion_setting.inference_steps,
                    guidance_scale=guidance_scale,
                    num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                    **edit_args,
                ).images

        else:
            if (
                lcm_diffusion_setting.diffusion_task
                == DiffusionTask.text_to_image.value
            ):
                print(f"Using {self.pipeline.__class__.__name__}")
                if self.pipeline.__class__.__name__ != "ZImagePipeline":
                    pipeline_extra_args["timesteps"] = self._get_timesteps()
                result_images = self.pipeline(
                    prompt=lcm_diffusion_setting.prompt,
                    negative_prompt=lcm_diffusion_setting.negative_prompt,
                    num_inference_steps=lcm_diffusion_setting.inference_steps,
                    guidance_scale=guidance_scale,
                    width=lcm_diffusion_setting.image_width,
                    height=lcm_diffusion_setting.image_height,
                    num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                    # timesteps=self._get_timesteps(),
                    **pipeline_extra_args,
                    **controlnet_args,
                ).images

            elif (
                lcm_diffusion_setting.diffusion_task
                == DiffusionTask.image_to_image.value
            ):
                print(f"Using {self.pipeline.__class__.__name__}")
                result_images = self.img_to_img_pipeline(
                    image=lcm_diffusion_setting.init_image,
                    strength=lcm_diffusion_setting.strength,
                    prompt=lcm_diffusion_setting.prompt,
                    negative_prompt=lcm_diffusion_setting.negative_prompt,
                    num_inference_steps=img_to_img_inference_steps,
                    guidance_scale=guidance_scale,
                    width=lcm_diffusion_setting.image_width,
                    height=lcm_diffusion_setting.image_height,
                    num_images_per_prompt=lcm_diffusion_setting.number_of_images,
                    **pipeline_extra_args,
                    **controlnet_args,
                ).images

        if self.txt2img_pipeline:  # In LCM or LCM-LoRA modes
            self.pipeline = self.txt2img_pipeline
            self.img_to_img_pipeline = self.img2img_pipeline

        for i, seed in enumerate(seeds):
            result_images[i].info["image_seed"] = seed

        return result_images

    def _init_gguf_diffusion(
        self,
        lcm_diffusion_setting: LCMDiffusionSetting,
    ):
        config = ModelConfig()

        config.model_path = lcm_diffusion_setting.gguf_model.diffusion_path
        config.diffusion_model_path = lcm_diffusion_setting.gguf_model.diffusion_path
        config.llm_path = lcm_diffusion_setting.gguf_model.t5xxl_path
        config.vae_path = lcm_diffusion_setting.gguf_model.vae_path

        config.n_threads = GGUF_THREADS
        print(f"GGUF Threads : {GGUF_THREADS} ")
        print("GGUF - Model config")
        pprint(lcm_diffusion_setting.gguf_model.model_dump())
        self.pipeline = GGUFDiffusion(
            get_app_path(),  # Place DLL in fastsdcpu folder
            config,
            True,
        )

    def _generate_images_gguf(
        self,
        lcm_diffusion_setting: LCMDiffusionSetting,
    ):
        if lcm_diffusion_setting.diffusion_task == DiffusionTask.text_to_image.value:
            t2iconfig = Txt2ImgConfig()
            t2iconfig.prompt = lcm_diffusion_setting.prompt
            t2iconfig.batch_count = lcm_diffusion_setting.number_of_images
            t2iconfig.cfg_scale = lcm_diffusion_setting.guidance_scale
            t2iconfig.height = lcm_diffusion_setting.image_height
            t2iconfig.width = lcm_diffusion_setting.image_width
            t2iconfig.sample_steps = lcm_diffusion_setting.inference_steps
            t2iconfig.sample_method = SampleMethod.EULER_A
            if lcm_diffusion_setting.use_seed:
                t2iconfig.seed = lcm_diffusion_setting.seed
            else:
                t2iconfig.seed = -1

            return self.pipeline.generate_text2mg(t2iconfig)
