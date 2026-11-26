from __future__ import annotations

import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from tomato_disease.config import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_CONFIDENCE_THRESHOLD,
    MINIMUM_VALIDATION_ACCURACY,
)
from tomato_disease.image_quality import assess_image_quality
from tomato_disease.inference import predict_with_heatmap
from tomato_disease.models import build_model
from tomato_disease.selective import meets_minimum_accuracy, should_abstain


@st.cache_resource
def load_checkpoint(checkpoint_path: str, modified_time: float):
    del modified_time
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    class_names = checkpoint["class_names"]
    model = build_model(checkpoint["architecture"], len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def main() -> None:
    st.set_page_config(page_title="Tomato leaf screening", page_icon=":leaves:")
    st.title("Tomato Leaf Disease Screening")
    st.caption(
        "A research prototype for ten tomato-leaf categories. It can say unsure; "
        "it is not an expert diagnosis or treatment recommendation."
    )

    checkpoints = sorted(DEFAULT_CHECKPOINT_DIR.glob("*.pt"))
    if not checkpoints:
        st.warning(
            "No trained checkpoint found. Train a model first with "
            "`python -m tomato_disease.train --architecture mobilenet_v3_small`."
        )
        return
    selected = st.selectbox("Model checkpoint", checkpoints, format_func=lambda path: path.name)
    uploaded = st.file_uploader(
        "Upload a clear tomato-leaf photo",
        type=["jpg", "jpeg", "png"],
        help="This model only recognizes tomato-leaf categories; other images may be misclassified.",
    )
    if uploaded is None:
        st.info("Use a well-lit photo showing the whole leaf, with minimal blur.")
        return

    try:
        with Image.open(uploaded) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return

    st.image(image, caption="Uploaded image", width="stretch")
    quality_ok, quality_reasons = assess_image_quality(image)
    model, checkpoint = load_checkpoint(str(selected), selected.stat().st_mtime)
    validation_accuracy = checkpoint.get("validation_accuracy")
    if not meets_minimum_accuracy(validation_accuracy, MINIMUM_VALIDATION_ACCURACY):
        accuracy_text = (
            f"{float(validation_accuracy):.1%}"
            if validation_accuracy is not None
            else "unavailable"
        )
        st.error(
            f"Disease screening is unavailable: checkpoint validation accuracy is "
            f"{accuracy_text}; at least {MINIMUM_VALIDATION_ACCURACY:.0%} is required."
        )
        st.info("Required next step: retrain this model, then select a checkpoint that meets the cutoff.")
        for quality_reason in quality_reasons:
            st.warning(quality_reason)
        return

    st.caption(
        f"Checkpoint validation accuracy: {validation_accuracy:.1%} "
        f"(minimum required: {MINIMUM_VALIDATION_ACCURACY:.0%})."
    )
    temperature = float(checkpoint.get("temperature", 1.0))
    probabilities, heatmap = predict_with_heatmap(model, image, temperature=temperature)
    rejected, reason = should_abstain(
        probabilities,
        quality_ok,
        max(
            float(checkpoint.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)),
            DEFAULT_CONFIDENCE_THRESHOLD,
        ),
        float(checkpoint.get("margin_threshold", 0.08)),
    )

    healthy_prediction = False
    if rejected:
        st.warning(f"Unsure. {reason}")
    else:
        class_index = int(probabilities.argmax())
        raw_class_name = checkpoint["class_names"][class_index]
        healthy_prediction = raw_class_name == "Tomato___healthy"
        if healthy_prediction:
            st.success(f"No disease found ({probabilities[class_index]:.1%} confidence).")
        else:
            class_name = raw_class_name.replace("Tomato___", "").replace("_", " ")
            st.success(f"Possible match: **{class_name}** ({probabilities[class_index]:.1%})")
    for quality_reason in quality_reasons:
        st.warning(quality_reason)

    if not rejected and not healthy_prediction:
        heatmap_rgb = ImageOps.colorize(
            heatmap,
            black=(0, 0, 0),
            white=(255, 0, 0),
        )
        overlay = Image.blend(image, heatmap_rgb, alpha=0.4)
        st.image(overlay, caption="Grad-CAM class-activation overlay (not a validated lesion mask)")
        st.caption(
            "The confidence cut-off is calibrated on the supplied curated validation split. "
            "Activation overlays do not prove lesion localization; obtain expert review before acting."
        )
    if rejected or quality_reasons:
        st.info("Retake the photo or ask a local agricultural extension worker to inspect the plant.")


if __name__ == "__main__":
    main()
