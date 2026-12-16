"""Optional offline Diffusers image backend. Model loading occurs per job, never at API startup."""

import gc
import hashlib
from pathlib import Path

from PIL import Image

from app.core.config import settings


class LocalDiffusionError(RuntimeError):
    pass


def _load_pipeline(model_path):
    try:
        import torch
        from diffusers import StableDiffusionPipeline
    except ImportError as exc:
        raise LocalDiffusionError(
            "Local AI backgrounds need the optional Diffusers and PyTorch dependencies."
        ) from exc
    pipeline = StableDiffusionPipeline.from_pretrained(
        str(model_path),
        torch_dtype=torch.float32,
        local_files_only=True,
        use_safetensors=True,
    )
    pipeline.to("cpu")
    if hasattr(pipeline, "enable_attention_slicing"):
        pipeline.enable_attention_slicing()
    if hasattr(pipeline, "enable_vae_slicing"):
        pipeline.enable_vae_slicing()
    return pipeline


def _seed_generator(prompt):
    import torch
    seed = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:4], "big")
    return torch.Generator(device="cpu").manual_seed(seed)


def generate_local_background(prompt, negative_prompt, output_path, width, height):
    model_path = Path(settings.background_model_path).resolve()
    if not settings.background_license_note.strip():
        raise LocalDiffusionError(
            "Set VERSEAI_BACKGROUND_LICENSE_NOTE after reviewing the selected model's license."
        )
    if not model_path.is_dir():
        raise LocalDiffusionError(
            f"Local image model is missing at {model_path}; configure a compatible Diffusers model folder."
        )
    pipeline = _load_pipeline(model_path)
    try:
        result = pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=432,
            height=768,
            num_inference_steps=max(1, min(8, settings.background_steps)),
            guidance_scale=max(0.0, min(12.0, settings.background_guidance_scale)),
            generator=_seed_generator(prompt),
            num_images_per_prompt=1,
        )
        image = result.images[0].convert("RGB")
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="JPEG", quality=94, optimize=True)
        return path
    finally:
        del pipeline
        gc.collect()
