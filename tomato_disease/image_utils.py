from __future__ import annotations

from PIL import Image, ImageOps


def square_pad_with_geometry(
    image: Image.Image,
    size: int = 224,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    scale = min(size / rgb.width, size / rgb.height)
    width = max(1, round(rgb.width * scale))
    height = max(1, round(rgb.height * scale))
    resized = rgb.resize((width, height), Image.Resampling.LANCZOS)
    left = (size - width) // 2
    top = (size - height) // 2
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    canvas.paste(resized, (left, top))
    return canvas, (left, top, width, height)


def square_pad(image: Image.Image, size: int = 224) -> Image.Image:
    return square_pad_with_geometry(image, size)[0]


def project_heatmap_to_original(
    heatmap: Image.Image,
    original_size: tuple[int, int],
    geometry: tuple[int, int, int, int],
) -> Image.Image:
    left, top, width, height = geometry
    crop = heatmap.crop((left, top, left + width, top + height))
    return crop.resize(original_size, Image.Resampling.BILINEAR)
