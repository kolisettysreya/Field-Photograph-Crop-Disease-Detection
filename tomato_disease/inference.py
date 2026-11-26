from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageOps
from torchvision import transforms

from .config import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD
from .image_utils import project_heatmap_to_original, square_pad_with_geometry


def inference_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )


def predict_with_heatmap(
    model: torch.nn.Module,
    image: Image.Image,
    target_class: int | None = None,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, Image.Image]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    model.eval()
    image = ImageOps.exif_transpose(image).convert("RGB")
    padded, geometry = square_pad_with_geometry(image, IMAGE_SIZE)
    tensor = inference_transform()(padded).unsqueeze(0)
    target_layer = model.features[-1]
    captured: dict[str, torch.Tensor] = {}

    def capture_activation(_module: torch.nn.Module, _inputs: object, output: torch.Tensor) -> None:
        captured["activation"] = output
        output.retain_grad()

    hook = target_layer.register_forward_hook(capture_activation)
    model.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            logits = model(tensor)
            class_index = int(logits.argmax(dim=1).item()) if target_class is None else target_class
            logits[0, class_index].backward()
            activation = captured["activation"]
            gradients = activation.grad
            if gradients is None:
                raise RuntimeError("Grad-CAM gradients were not captured")
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = functional.relu((weights * activation).sum(dim=1, keepdim=True))
            cam = functional.interpolate(
                cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
            )[0, 0]
            cam = cam.detach()
            cam_min = float(cam.min())
            cam_max = float(cam.max())
            if cam_max > cam_min:
                cam = (cam - cam_min) / (cam_max - cam_min)
            heat_values = (cam.cpu().numpy() * 255).astype(np.uint8)
    finally:
        hook.remove()

    heatmap = Image.fromarray(heat_values, mode="L")
    heatmap = project_heatmap_to_original(heatmap, image.size, geometry)
    probabilities = torch.softmax(logits.detach().cpu().squeeze(0) / temperature, dim=0)
    return probabilities, heatmap
