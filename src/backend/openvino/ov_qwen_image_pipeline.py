"""OpenVINO pipeline for few-step Qwen-Image 2.1 models: text-to-image and editing with up to 10 reference images. It
runs the 2-step DMD2 build (LoRA merged in) and the 4-step Lightning v2-RL build; the model directory's config sets
the model name and its fixed sigmas. It is called like a diffusers / optimum-intel OVDiffusionPipeline (``pipe(prompt, ...).images``,
``scheduler``, ``to``, ``compile``), so apps built on those can load it.

Runtime needs only openvino, numpy, pillow and the tokenizer (no torch). Build the model directory once with
``qwen-image-ov-export`` (see qwen_image_ov/export.py), or load one from the Hugging Face Hub by its repo id.

Ported from diffusers' QwenImage21Pipeline and transformers' Qwen3-VL; the comments say where it differs.

FastSD CPU copy of qwen_image_ov/pipeline.py; it differs only in returning RGB instead of RGBA images.
"""

import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Sequence

import numpy as np
import openvino as ov
from PIL import Image, ImageOps
from tqdm.auto import tqdm

CONFIG_NAME = "qwen_image_ov.json"
TEXT_ENCODER = "text_encoder/openvino_model.xml"
VISION_ENCODER = "vision_encoder/openvino_model.xml"
TRANSFORMER = "transformer/openvino_model.xml"
VAE_DECODER = "vae_decoder/openvino_model.xml"
VAE_ENCODER = "vae_encoder/openvino_model.xml"
TOKENIZER = "tokenizer"

VAE_SCALE = 16  # one latent token covers 16x16 pixels
SIZE_MULTIPLE = 32  # one image slot of the prompt covers 32x32 pixels, or 2x2 latent tokens
LATENTS_PER_SLOT = 4
LATENT_CHANNELS = 64
TEXT_DIM = 4096
AXES_DIM = (16, 56, 56)
THETA = 10000
DEEPSTACK = 3
MAX_REFERENCES = 10

SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
IMAGE_TOKEN = "<|image_pad|>"


def step_count(config: dict) -> int:
    """Denoising steps of a model directory's config: one per fixed sigma."""
    return len(config["sigmas"])


def model_name(config: dict) -> str:
    """The config's ``model_name``; directories exported before it existed get "Qwen-Image 2.1 <steps>-step"."""
    return config.get("model_name") or f"Qwen-Image 2.1 {step_count(config)}-step"


def resolve_model_dir(model_id: str | Path, revision: str | None = None, token: str | bool | None = None,
                      local_files_only: bool = False, hf_cache_dir: str | Path | None = None) -> Path:
    """A local directory as is; otherwise a Hugging Face Hub repo id, downloaded once into the Hub cache."""
    if Path(model_id).is_dir():
        return Path(model_id)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(model_id), revision=revision, token=token,
                                  local_files_only=local_files_only, cache_dir=hf_cache_dir))


def calculate_dimensions(target_area: int, ratio: float) -> tuple[int, int]:
    """(width, height) of the given area and ratio, sides rounded to multiples of 32, as diffusers."""
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return round(width / SIZE_MULTIPLE) * SIZE_MULTIPLE, round(height / SIZE_MULTIPLE) * SIZE_MULTIPLE


def prepare_reference(image: Image.Image, resolution: int) -> Image.Image:
    """RGBA at the area of ``resolution`` squared, keeping the ratio. One resize feeds both the vision and VAE encoders."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    size = calculate_dimensions(resolution * resolution, image.width / image.height)
    return image.resize(size, Image.Resampling.LANCZOS)


def flatten_alpha(image: Image.Image) -> Image.Image:
    """The checkpoint was trained with alpha composited over white for the vision encoder; the VAE reads all four channels."""
    white = Image.new("RGB", image.size, (255, 255, 255))
    white.paste(image, mask=image.getchannel("A"))
    return white


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2-VL image processor: sides multiples of ``factor``, area within [min_pixels, max_pixels]."""
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = max(factor, math.floor(height / beta / factor) * factor), max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def patchify(image: Image.Image, vision: dict) -> tuple[np.ndarray, tuple[int, int]]:
    """RGB image -> flattened patches (h*w, 3*tp*p*p) in merge-block order and its patch grid (h, w), as
    Qwen2VLImageProcessor. One image is one frame pair."""
    p, tp, m = vision["patch_size"], vision["temporal_patch_size"], vision["merge_size"]
    h, w = smart_resize(image.height, image.width, p * m, vision["min_pixels"], vision["max_pixels"])
    if (w, h) != image.size:
        image = image.resize((w, h), Image.Resampling.BICUBIC)
    mean, std = np.array(vision["image_mean"], np.float32), np.array(vision["image_std"], np.float32)
    pixels = (np.asarray(image, np.float32) * np.float32(vision["rescale_factor"]) - mean) / std
    pixels = np.repeat(pixels.transpose(2, 0, 1)[None], tp, axis=0)
    gh, gw = h // p, w // p
    patches = pixels.reshape(1, tp, 3, gh // m, m, p, gw // m, m, p).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(patches.reshape(gh * gw, 3 * tp * p * p)), (gh, gw)


def merge_block_coords(h: int, w: int, merge: int) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of each of the h*w patches, in merge-block order."""
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    block = (h // merge, merge, w // merge, merge)
    return rows.reshape(block).transpose(0, 2, 1, 3).ravel(), cols.reshape(block).transpose(0, 2, 1, 3).ravel()


def vision_inputs(h: int, w: int, merge: int, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear (align_corners) resampling of the learned (side, side) position table onto the patch grid, as
    (N, 4) table indices and (N, 4) weights, and the (N, 2) rotary positions."""
    rows, cols = merge_block_coords(h, w, merge)

    def taps(position: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scaled = position.astype(np.float32) * (side - 1) / max(size - 1, 1)
        low = np.floor(scaled).astype(np.int64).clip(0, side - 1)
        return low, np.minimum(low + 1, side - 1), scaled - low

    r0, r1, dr = taps(rows, h)
    c0, c1, dc = taps(cols, w)
    indices = np.stack([r0 * side + c0, r0 * side + c1, r1 * side + c0, r1 * side + c1], axis=1)
    weights = np.stack([(1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc], axis=1).astype(np.float32)
    return indices.astype(np.int64), weights, np.stack([rows, cols], axis=1).astype(np.int64)


def text_positions(input_ids: np.ndarray, grids: Sequence[tuple[int, int]], image_token_id: int, merge: int) -> np.ndarray:
    """(3, L) M-RoPE positions (temporal, height, width) of one sequence (Qwen3VLModel.get_rope_index): text advances
    all three together; an image spans its merged grid and advances them by its longer side."""
    tokens, parts, start, position = input_ids.tolist(), [], 0, 0
    for h, w in grids:
        end = tokens.index(image_token_id, start)
        parts.append(np.broadcast_to(np.arange(position, position + end - start), (3, end - start)))
        position += end - start
        gh, gw = h // merge, w // merge
        hi, wi = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        parts.append(np.stack([np.full(gh * gw, position), hi.ravel() + position, wi.ravel() + position]))
        position += max(gh, gw)
        start = end + gh * gw
    parts.append(np.broadcast_to(np.arange(position, position + len(tokens) - start), (3, len(tokens) - start)))
    return np.concatenate(parts, axis=1).astype(np.int64)


@dataclass
class JointLayout:
    """The joint text/image sequence of one sample, S tokens long: the transformer's inputs that depend only on the layout."""

    order: np.ndarray  # (S,) int64, into concat(text tokens, latent tokens)
    target_mask: np.ndarray  # (S,) bool
    attention_mask: np.ndarray  # (1, 1, S, S) bool
    rope_cos: np.ndarray  # (S, 64)
    rope_sin: np.ndarray  # (S, 64)


def joint_rope(is_image: np.ndarray, shapes: Sequence[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """QwenImage21Rope with the complex table written as cos and sin: text advances all three axes; an image block
    freezes the frame axis where the text reached and lays out its tokens on a grid centred on zero."""
    flags = is_image.tolist()
    frame, rows, cols = [], [], []
    cursor = position = 0
    for h, w in shapes:
        block_start = flags.index(True, cursor)
        text_len = block_start - cursor
        frame.extend(range(position, position + text_len))
        position += text_len
        cursor = block_start + h * w
        frame.extend([position] * (h * w))
        position += max(h, w)
        rows.extend(r for r in range(-(h - h // 2), h // 2) for _ in range(w))
        cols.extend(c for _ in range(h) for c in range(-(w - w // 2), w // 2))
    if cursor < len(flags):
        frame.extend(range(position, position + len(flags) - cursor))
    frame = np.array(frame, np.int64)
    height, width = frame.copy(), frame.copy()
    height[is_image], width[is_image] = rows, cols

    cos, sin = [], []
    for index, dim in zip((frame, height, width), AXES_DIM):
        inv_freq = 1.0 / np.float32(THETA) ** (np.arange(0, dim, 2, dtype=np.float32) / dim)
        angles = index.astype(np.float32)[:, None] * inv_freq
        cos.append(np.cos(angles))
        sin.append(np.sin(angles))
    return np.concatenate(cos, axis=1).astype(np.float32), np.concatenate(sin, axis=1).astype(np.float32)


def block_causal_mask(block_ids: np.ndarray) -> np.ndarray:
    """(q >= k) or same image block: causal over the sequence, bidirectional inside each image. block_ids is -1 for text."""
    same_block = (block_ids[:, None] == block_ids[None, :]) & (block_ids[:, None] >= 0)
    return (np.tri(len(block_ids), dtype=bool) | same_block)[None, None]


def joint_layout(slots: np.ndarray, shapes: Sequence[tuple[int, int]]) -> JointLayout:
    """``slots`` (L,) marks the prompt's image slots, ``shapes`` the (h, w) in latent tokens of each reference and last
    the target. Each slot stands for 4 latent tokens, and the target's slots follow the prompt."""
    tokens = [h * w for h, w in shapes]
    if sum(tokens[:-1]) != int(slots.sum()) * LATENTS_PER_SLOT:
        raise ValueError(f"the prompt has {int(slots.sum())} image slots for {sum(tokens[:-1])} reference latent tokens")
    all_slots = np.concatenate([slots, np.ones(tokens[-1] // LATENTS_PER_SLOT, bool)])
    is_image = np.repeat(all_slots, np.where(all_slots, LATENTS_PER_SLOT, 1))
    text_count = int((~is_image).sum())

    order = np.zeros(len(is_image), np.int64)
    order[~is_image] = np.arange(text_count)
    order[is_image] = text_count + np.arange(sum(tokens))

    block_ids = np.full(len(is_image), -1, np.int64)
    block_ids[is_image] = np.repeat(np.arange(len(tokens)), tokens)
    rope_cos, rope_sin = joint_rope(is_image, shapes)
    return JointLayout(order, block_ids == len(tokens) - 1, block_causal_mask(block_ids), rope_cos, rope_sin)


class FixedSigmaEulerScheduler:
    """Euler steps of the flow-matching ODE over the model's fixed sigmas, in numpy, with the method names of diffusers'
    FlowMatchEulerDiscreteScheduler. Dynamic shifting and shift_terminal of the base config stay off: the few-step
    model was distilled on these exact sigmas. ``timesteps`` are sigmas in [0, 1], as the transformer takes them."""

    order = 1

    def __init__(self, sigmas: Sequence[float]):
        self.config = SimpleNamespace(sigmas=list(sigmas), shift=1.0, use_dynamic_shifting=False)
        self.sigmas = self.timesteps = np.zeros(0, np.float32)
        self._step_index = 0

    def set_timesteps(self, num_inference_steps: int | None = None) -> None:
        if num_inference_steps not in (None, len(self.config.sigmas)):
            raise ValueError(f"num_inference_steps must be {len(self.config.sigmas)}, the steps the model was "
                             f"distilled for, not {num_inference_steps}")
        self.sigmas = np.array([*self.config.sigmas, 0.0], np.float32)
        self.timesteps = self.sigmas[:-1]
        self._step_index = 0

    def step(self, model_output: np.ndarray, timestep: float, sample: np.ndarray) -> np.ndarray:
        """One Euler step: sample + (sigma_next - sigma) * velocity. Steps must follow ``timesteps`` in order."""
        dt = self.sigmas[self._step_index + 1] - self.sigmas[self._step_index]
        self._step_index += 1
        return sample + dt * model_output


@dataclass
class QwenImagePipelineOutput:
    """As diffusers' pipeline outputs: ``images`` is a list of RGB PIL images, or an array for output_type "np"
    (N, H, W, 3) in [0, 1] or "latent" (N, 64, H/16, W/16)."""

    images: list[Image.Image] | np.ndarray


def seeds_for(count: int, seed: int | None, generator) -> list[int]:
    """One seed per image: ``seed + i``; else from ``generator`` (an int seed, a torch.Generator, numpy
    Generator/RandomState, or a list of them, one per image); else drawn from numpy's global state, so
    np.random.seed() repeats a run. Noise comes from numpy, so results never match a torch seed."""
    if seed is not None:
        return [(seed + i) % 2**32 for i in range(count)]
    if isinstance(generator, (int, np.integer)) and not isinstance(generator, bool):
        return seeds_for(count, int(generator), None)
    if isinstance(generator, (list, tuple)):
        if len(generator) != count:
            raise ValueError(f"{len(generator)} generators for {count} images")
        return [seeds_for(1, None, g)[0] for g in generator]
    if hasattr(generator, "initial_seed"):
        return [(generator.initial_seed() + i) % 2**32 for i in range(count)]
    if isinstance(generator, np.random.Generator):
        return [int(s) for s in generator.integers(2**32, size=count)]
    source = generator if isinstance(generator, np.random.RandomState) else np.random
    return [int(s) for s in source.randint(2**32, size=count, dtype=np.int64)]


class OVQwenImagePipeline:
    """Qwen-Image 2.1 text-to-image and editing on OpenVINO, called like a diffusers / optimum-intel OVDiffusionPipeline.

    >>> pipe = OVQwenImagePipeline.from_pretrained("models/qwen-image-2.1-dmd2-2step-ov-int4")
    >>> image = pipe("a red fox in fresh snow, golden hour", width=512, height=512, seed=42).images[0]
    >>> night = pipe("the same scene at night under a full moon", image=image, seed=42).images[0]
    """

    def __init__(self, model_dir: str | Path, device: str = "CPU", cache_dir: str | Path | None = None,
                 ov_config: dict | None = None, compile: bool = True):
        from transformers import AutoTokenizer

        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / CONFIG_NAME).read_text())
        self._device = device.upper()
        self.core = ov.Core()
        if cache_dir is not None:
            self.core.set_property({"CACHE_DIR": str(cache_dir)})
        self.ov_config = {"PERFORMANCE_HINT": "LATENCY", **(ov_config or {})}
        self.text_encoder = self.vision_encoder = self.transformer = self.vae_decoder = self.vae_encoder = None
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir / TOKENIZER)
        self.scheduler = FixedSigmaEulerScheduler(self.config["sigmas"])
        self.latents_mean = np.array(self.config["latents_mean"], np.float32).reshape(1, LATENT_CHANNELS, 1, 1)
        self.latents_std = np.array(self.config["latents_std"], np.float32).reshape(1, LATENT_CHANNELS, 1, 1)
        self.timings: dict[str, list[float]] = {}
        self._progress_bar_config: dict = {}
        if compile:
            self.compile()

    @classmethod
    def from_pretrained(cls, model_id: str | Path, revision: str | None = None, token: str | bool | None = None,
                        local_files_only: bool = False, hf_cache_dir: str | Path | None = None,
                        **kwargs) -> "OVQwenImagePipeline":
        """``model_id`` is a model directory or a Hub repo id (see ``resolve_model_dir``). ``kwargs`` go to the
        constructor: ``device``, ``ov_config``, ``compile``, and ``cache_dir``, the OpenVINO compiled-model cache."""
        return cls(resolve_model_dir(model_id, revision, token, local_files_only, hf_cache_dir), **kwargs)

    @property
    def device(self) -> str:
        return self._device

    @property
    def model_name(self) -> str:
        """Display name from the config, e.g. "Qwen-Image 2.1 Lightning v2-RL 4-step"."""
        return model_name(self.config)

    @property
    def num_steps(self) -> int:
        """The fixed step count of this model; ``num_inference_steps`` must be this or None."""
        return step_count(self.config)

    @property
    def num_timesteps(self) -> int:
        """Denoising steps of the current (or last) call."""
        return len(self.scheduler.timesteps)

    def compile(self) -> None:
        """Compile the models for ``device``; done on first use when loaded with ``compile=False`` or after ``to``."""
        if self.transformer is not None:
            return
        compile = lambda name: self.core.compile_model(self.model_dir / name, self._device,
                                                       self.ov_config).create_infer_request()
        optional = lambda name: compile(name) if (self.model_dir / name).exists() else None
        self.text_encoder = compile(TEXT_ENCODER)
        self.transformer = compile(TRANSFORMER)
        self.vae_decoder = compile(VAE_DECODER)
        self.vision_encoder = optional(VISION_ENCODER)
        self.vae_encoder = optional(VAE_ENCODER)

    def clear_requests(self) -> None:
        self.text_encoder = self.vision_encoder = self.transformer = self.vae_decoder = self.vae_encoder = None

    def set_progress_bar_config(self, **kwargs) -> None:
        """tqdm options for the per-image denoising bar, as in diffusers (e.g. ``disable=True``, ``leave=False``)."""
        self._progress_bar_config = kwargs

    def progress_bar(self, iterable=None, total: int | None = None) -> tqdm:
        return tqdm(iterable, total=total, **self._progress_bar_config)

    def reshape(self, batch_size: int = -1, height: int = -1, width: int = -1, num_images_per_prompt: int = -1,
                **kwargs) -> "OVQwenImagePipeline":
        """As optimum-intel's reshape, but the models stay dynamic, so this only checks the size."""
        for name, value in (("height", height), ("width", width)):
            if value != -1 and value % SIZE_MULTIPLE:
                raise ValueError(f"{name} must be a multiple of {SIZE_MULTIPLE}, not {value}")
        return self

    def to(self, device: str) -> "OVQwenImagePipeline":
        """Move to another OpenVINO device; the models recompile on the next call."""
        self._device = device.upper()
        self.clear_requests()
        return self

    def _timed(self, stage: str, start: float) -> None:
        self.timings.setdefault(stage, []).append(time.perf_counter() - start)

    def encode_vision(self, image: Image.Image) -> tuple[list[np.ndarray], tuple[int, int]]:
        """Flattened reference -> [image_features, deepstack_0..2], each (N/4, 4096), and its patch grid (h, w)."""
        start = time.perf_counter()
        vision = self.config["vision"]
        patches, (h, w) = patchify(image, vision)
        side = int(vision["num_position_embeddings"] ** 0.5)
        indices, weights, positions = vision_inputs(h, w, vision["merge_size"], side)
        result = self.vision_encoder.infer({"pixel_values": patches, "interp_indices": indices, "interp_weights": weights,
                                            "position_ids": positions})
        features = [result[i].copy() for i in range(DEEPSTACK + 1)]
        self._timed("vision", start)
        return features, (h, w)

    def encode_prompt(self, prompt: str, references: Sequence[Image.Image] = ()) -> tuple[np.ndarray, np.ndarray]:
        """Prompt and prepared references -> text tokens (T, 4096), without the system prefix and the image slots, and
        the (L,) image-slot mask of the prompt without the system prefix.

        The template goes straight to the tokenizer, not through apply_chat_template: the two tokenize differently
        and the checkpoint expects this one.
        """
        vision = [self.encode_vision(flatten_alpha(image)) for image in references]
        merge = self.config["vision"]["merge_size"]
        images = " ".join(f"<image{i + 1}><|vision_start|>{IMAGE_TOKEN * ((h // merge) * (w // merge))}<|vision_end|>"
                          for i, (_, (h, w)) in enumerate(vision))
        text = (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{images}{prompt or ' '}<|im_end|>\n"
                "<|im_start|>assistant\n")
        start = time.perf_counter()
        input_ids = self.tokenizer(text, return_tensors="np")["input_ids"].astype(np.int64)
        token_id = self.config["image_token_id"]
        slots = input_ids[0] == token_id
        positions = text_positions(input_ids[0], [grid for _, grid in vision], token_id, merge)
        dense = np.zeros((DEEPSTACK + 1, input_ids.shape[1], TEXT_DIM), np.float32)
        if vision:
            dense[:, slots] = np.concatenate([features for features, _ in vision], axis=1)
        inputs = {"input_ids": input_ids, "position_ids": positions[:, None], "image_features": dense[0]}
        inputs |= {f"deepstack_{i}": dense[i + 1] for i in range(DEEPSTACK)}
        hidden = self.text_encoder.infer(inputs)[0]
        drop = self.config["drop_idx"]
        tokens, slots = hidden[drop:], slots[drop:]
        self._timed("text_encoder", start)
        return tokens[~slots].copy(), slots

    def encode_references(self, references: Sequence[Image.Image]) -> np.ndarray:
        """Prepared references -> normalized latent tokens (M, 64), M = 0 for none."""
        tokens = [np.zeros((0, LATENT_CHANNELS), np.float32)]
        start = time.perf_counter()
        for reference in references:
            pixels = (np.asarray(reference, np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
            latent = (self.vae_encoder.infer([pixels])[0] - self.latents_mean) / self.latents_std
            tokens.append(latent[0].reshape(LATENT_CHANNELS, -1).T.copy())
        if references:
            self._timed("vae_encoder", start)
        return np.concatenate(tokens)

    def __call__(self, prompt: str | Sequence[str], image: Image.Image | Sequence[Image.Image] | None = None,
                 height: int | None = None, width: int | None = None, num_inference_steps: int | None = None,
                 guidance_scale: float | None = None, negative_prompt: str | Sequence[str] | None = None,
                 num_images_per_prompt: int = 1, generator=None, output_type: str = "pil", return_dict: bool = True,
                 callback_on_step_end: Callable[["OVQwenImagePipeline", int, float, dict], dict] | None = None,
                 callback_on_step_end_tensor_inputs: Sequence[str] = ("latents",), seed: int | None = None,
                 output_resolution: int | None = None) -> QwenImagePipelineOutput | tuple:
        """Generate ``num_images_per_prompt`` images per prompt; with ``image`` (one, or a list of up to 10 references),
        edit or compose them as the prompt says. Returns ``.images`` as diffusers pipelines do, or ``(images,)`` with
        ``return_dict=False``.

        References are resized to the area of ``output_resolution`` squared (default 512). The size defaults to
        ``output_resolution`` squared, or that area at the last reference's ratio. Always ``num_steps`` steps (2 or 4,
        from the config) with no CFG: ``guidance_scale`` and ``negative_prompt`` are accepted for diffusers
        compatibility and ignored.
        """
        if guidance_scale is not None and guidance_scale > 1:
            warnings.warn(f"guidance_scale={guidance_scale} is ignored: the {self.num_steps}-step model runs without CFG")
        if negative_prompt:
            warnings.warn(f"negative_prompt is ignored: it needs CFG, which the {self.num_steps}-step model runs without")
        if output_type not in ("pil", "np", "latent"):
            raise ValueError(f"output_type must be 'pil', 'np' or 'latent', not {output_type!r}")
        if set(callback_on_step_end_tensor_inputs) - {"latents"}:
            raise ValueError("callback_on_step_end_tensor_inputs supports only 'latents'")
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        images = [image] if isinstance(image, Image.Image) else list(image or ())
        if len(images) > MAX_REFERENCES:
            raise ValueError(f"at most {MAX_REFERENCES} reference images")
        self.scheduler.set_timesteps(num_inference_steps)  # raises on any other step count

        resolution = output_resolution or self.config["output_resolution"]
        references = [prepare_reference(reference, resolution) for reference in images]
        default_width, default_height = references[-1].size if references else (resolution, resolution)
        width, height = width or default_width, height or default_height
        if width <= 0 or height <= 0 or width % SIZE_MULTIPLE or height % SIZE_MULTIPLE:
            raise ValueError(f"width and height must be positive multiples of {SIZE_MULTIPLE}, not {width}x{height}")

        seeds = seeds_for(len(prompts) * num_images_per_prompt, seed, generator)
        self.last_seed = seeds[0]
        self.timings = {}
        self.compile()
        if references and (self.vision_encoder is None or self.vae_encoder is None):
            raise RuntimeError(f"{self.model_dir} has no {VISION_ENCODER} or {VAE_ENCODER}; "
                               "re-run qwen-image-ov-export to edit images")

        reference_tokens = self.encode_references(references)
        h, w = height // VAE_SCALE, width // VAE_SCALE
        shapes = [(r.height // VAE_SCALE, r.width // VAE_SCALE) for r in references] + [(h, w)]
        outputs = []
        for index, seed in enumerate(seeds):
            if index % num_images_per_prompt == 0:
                text, slots = self.encode_prompt(prompts[index // num_images_per_prompt], references)
                layout = joint_layout(slots, shapes)
                inputs = {"text_embeds": text, "joint_order": layout.order, "target_mask": layout.target_mask,
                          "attention_mask": layout.attention_mask, "rope_cos": layout.rope_cos, "rope_sin": layout.rope_sin}
            x = np.random.default_rng(seed).standard_normal((h * w, LATENT_CHANNELS), dtype=np.float32)
            self.scheduler.set_timesteps(num_inference_steps)
            for step, sigma in enumerate(self.progress_bar(self.scheduler.timesteps)):
                start = time.perf_counter()
                result = self.transformer.infer({**inputs, "latents": np.concatenate([reference_tokens, x]),
                                                 "timestep": np.array([sigma], np.float32)})[0]
                x = self.scheduler.step(result[-h * w:], sigma, x)
                self._timed("steps", start)
                if callback_on_step_end is not None:
                    x = (callback_on_step_end(self, step, float(sigma), {"latents": x}) or {}).get("latents", x)

            latent = np.ascontiguousarray(x.T.reshape(LATENT_CHANNELS, h, w)[None])
            if output_type == "latent":
                outputs.append(latent[0])
                continue
            start = time.perf_counter()
            pixels = self.vae_decoder.infer([latent * self.latents_std + self.latents_mean])[0][0]
            self._timed("vae_decoder", start)
            array = ((np.clip(pixels, -1.0, 1.0) / 2.0 + 0.5) * 255.0).round().astype(np.uint8).transpose(1, 2, 0)
            # The VAE decodes RGBA; FastSD CPU saves JPEG too, which has no alpha, so keep RGB
            outputs.append(Image.fromarray(np.ascontiguousarray(array[..., :3])))

        if output_type == "np":
            outputs = np.stack([np.asarray(result, np.float32) / 255.0 for result in outputs])
        elif output_type == "latent":
            outputs = np.stack(outputs)
        return QwenImagePipelineOutput(images=outputs) if return_dict else (outputs,)
