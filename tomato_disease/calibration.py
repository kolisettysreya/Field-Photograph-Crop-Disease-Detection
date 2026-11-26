from __future__ import annotations

import torch
import torch.nn.functional as functional


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fit one positive temperature on held-out validation logits."""
    if logits.ndim != 2 or labels.ndim != 1 or logits.size(0) != labels.size(0):
        raise ValueError("Expected logits [samples, classes] and labels [samples]")
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    validation_logits = logits.detach().to(dtype=torch.float64)
    validation_labels = labels.detach().to(dtype=torch.long)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp()
        loss = functional.cross_entropy(validation_logits / temperature, validation_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(min=0.05, max=20.0))


def choose_confidence_threshold(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    target_error: float = 0.1,
    minimum_selected: int = 30,
    fallback: float = 0.75,
) -> float:
    """Choose a validation threshold at or above the required confidence floor."""
    if not 0 <= target_error < 1:
        raise ValueError("target_error must be in [0, 1)")
    if not 0 <= fallback <= 1:
        raise ValueError("fallback must be between zero and one")
    probabilities = torch.softmax(logits / temperature, dim=1)
    confidence, predicted = probabilities.max(dim=1)
    correct = predicted.eq(labels)
    candidates = torch.unique(confidence, sorted=True)
    selected_threshold = fallback
    for candidate in candidates:
        if float(candidate) < fallback:
            continue
        accepted = confidence >= candidate
        count = int(accepted.sum())
        if count >= minimum_selected:
            error = float((~correct[accepted]).float().mean())
            if error <= target_error:
                selected_threshold = float(candidate)
                break
    return selected_threshold
