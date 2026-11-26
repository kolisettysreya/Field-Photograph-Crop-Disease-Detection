from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def assess_image_quality(image: Image.Image) -> tuple[bool, list[str]]:
    """Return conservative capture-quality flags, not a disease or OOD judgement."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    reasons: list[str] = []
    if min(rgb.size) < 128:
        reasons.append("Image resolution is too low; retake a closer, sharper photo.")

    sample = rgb.copy()
    sample.thumbnail((256, 256), Image.Resampling.BILINEAR)
    grayscale = np.asarray(sample.convert("L"), dtype=np.float32)
    brightness = float(grayscale.mean())
    if brightness < 25:
        reasons.append("Image is very dark; move to brighter, even light.")
    elif brightness > 238:
        reasons.append("Image is overexposed; avoid direct glare.")
    if float(grayscale.std()) < 8:
        reasons.append("Image has very little visible contrast.")
    edge_strength = float(np.asarray(sample.filter(ImageFilter.FIND_EDGES)).std())
    if edge_strength < 3:
        reasons.append("Image appears blurred or lacks visible detail.")
    return not reasons, reasons
