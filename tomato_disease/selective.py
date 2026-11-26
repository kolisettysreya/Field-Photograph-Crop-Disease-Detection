from __future__ import annotations

import torch


def meets_minimum_accuracy(
    validation_accuracy: float | None,
    minimum_accuracy: float,
) -> bool:
    if not 0 <= minimum_accuracy <= 1:
        raise ValueError("minimum_accuracy must be between zero and one")
    return (
        validation_accuracy is not None
        and 0 <= validation_accuracy <= 1
        and validation_accuracy >= minimum_accuracy
    )


def should_abstain(
    probabilities: torch.Tensor,
    quality_ok: bool,
    confidence_threshold: float,
    margin_threshold: float,
) -> tuple[bool, str | None]:
    if not quality_ok:
        return True, "Image quality check failed."
    if probabilities.ndim != 1 or probabilities.numel() < 2:
        raise ValueError("Expected a one-dimensional probability vector with at least two classes")
    top = torch.topk(probabilities, k=2).values
    if float(top[0]) < confidence_threshold:
        return True, "Prediction confidence is below the calibrated threshold."
    if float(top[0] - top[1]) < margin_threshold:
        return True, "Top predictions are too close to distinguish reliably."
    return False, None
