from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


SYNTHETIC_SCENES = (
    "low_light",
    "overexposed",
    "blur",
    "noise",
    "occlusion",
)
CRITICAL_SCENES = frozenset({"low_light", "blur", "occlusion"})


def apply_corruption(image: Image.Image, scene: str) -> Image.Image:
    """Apply deterministic, label-preserving proxies; these are not real field samples."""
    if scene == "clean":
        return image.copy()
    if scene == "low_light":
        return ImageEnhance.Brightness(image).enhance(0.35)
    if scene == "overexposed":
        return ImageEnhance.Brightness(image).enhance(1.7)
    if scene == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=5))
    if scene == "noise":
        values = np.asarray(image.convert("RGB"), dtype=np.int16)
        rng = np.random.default_rng(2025)
        noise = rng.normal(0, 28, size=values.shape)
        return Image.fromarray(np.clip(values + noise, 0, 255).astype(np.uint8))
    if scene == "occlusion":
        result = image.copy().convert("RGB")
        draw = ImageDraw.Draw(result)
        width, height = result.size
        draw.rectangle(
            (width // 3, height // 3, width * 2 // 3, height * 2 // 3),
            fill=(28, 35, 25),
        )
        return result
    raise ValueError(f"Unknown synthetic scene: {scene}")
