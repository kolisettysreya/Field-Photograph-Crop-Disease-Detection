from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SelectiveMetrics:
    accuracy: float
    coverage: float
    selective_accuracy: float
    abstention_rate: float
    abstention_correctness: float | None
    critical_scene_failure_rate: float | None


def macro_accuracy(
    labels: Iterable[int],
    predictions: Iterable[int],
    class_count: int,
) -> float:
    labels_list = list(labels)
    predictions_list = list(predictions)
    if class_count < 1 or len(labels_list) == 0 or len(labels_list) != len(predictions_list):
        raise ValueError("Expected equal non-empty label/prediction lists and positive class_count")
    class_accuracies: list[float] = []
    for label in range(class_count):
        indices = [index for index, value in enumerate(labels_list) if value == label]
        if indices:
            class_accuracies.append(
                sum(labels_list[index] == predictions_list[index] for index in indices)
                / len(indices)
            )
    return sum(class_accuracies) / len(class_accuracies)


def calculate_metrics(
    labels: Iterable[int],
    predictions: Iterable[int],
    abstained: Iterable[bool],
    expected_abstain: Iterable[bool] | None = None,
    critical_scene: Iterable[bool] | None = None,
) -> SelectiveMetrics:
    labels_list = list(labels)
    predictions_list = list(predictions)
    abstained_list = list(abstained)
    n = len(labels_list)
    if n == 0 or len(predictions_list) != n or len(abstained_list) != n:
        raise ValueError("Labels, predictions, and abstention flags must have equal non-zero lengths")
    correct = [actual == predicted for actual, predicted in zip(labels_list, predictions_list)]
    accepted = [not value for value in abstained_list]
    accepted_count = sum(accepted)

    correctness: float | None = None
    if expected_abstain is not None:
        expected = list(expected_abstain)
        if len(expected) != n:
            raise ValueError("expected_abstain must match labels")
        correctness = sum(
            rejected == should_reject
            for rejected, should_reject in zip(abstained_list, expected)
        ) / n

    critical_failure: float | None = None
    if critical_scene is not None:
        critical = list(critical_scene)
        if len(critical) != n:
            raise ValueError("critical_scene must match labels")
        critical_count = sum(critical)
        critical_failure = (
            sum(is_critical and is_accepted and not is_correct
                for is_critical, is_accepted, is_correct
                in zip(critical, accepted, correct)) / critical_count
            if critical_count
            else 0.0
        )

    return SelectiveMetrics(
        accuracy=sum(correct) / n,
        coverage=accepted_count / n,
        selective_accuracy=(
            sum(is_correct and is_accepted for is_correct, is_accepted in zip(correct, accepted))
            / accepted_count
            if accepted_count
            else 0.0
        ),
        abstention_rate=sum(abstained_list) / n,
        abstention_correctness=correctness,
        critical_scene_failure_rate=critical_failure,
    )
