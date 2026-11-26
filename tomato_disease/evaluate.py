from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import psutil
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import transforms

from .config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DATA_ROOT,
    DEFAULT_EVALUATION_DIR,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
)
from .data import LeafDataset, discover_dataset, split_records
from .image_utils import square_pad
from .metrics import calculate_metrics, macro_accuracy
from .models import build_model
from .robustness import CRITICAL_SCENES, SYNTHETIC_SCENES, apply_corruption
from .selective import should_abstain
from .image_quality import assess_image_quality
def make_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Lambda(lambda image: square_pad(image, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )


def evaluate_scene(
    model: torch.nn.Module,
    records: list,
    scene: str,
    checkpoint: dict[str, Any],
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[float]]:
    corruption = lambda image, requested_scene: apply_corruption(image, requested_scene)
    dataset = LeafDataset(records, transform=make_transform(), corruption=corruption, scene=scene)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    labels: list[int] = []
    predictions: list[int] = []
    abstained: list[bool] = []
    expected_abstain: list[bool] = []
    critical: list[bool] = []
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    temperature = float(checkpoint.get("temperature", 1.0))
    confidence_threshold = max(
        float(checkpoint.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)),
        DEFAULT_CONFIDENCE_THRESHOLD,
    )
    margin_threshold = float(checkpoint.get("margin_threshold", 0.08))

    model.eval()
    for images, batch_labels, paths in loader:
        started = time.perf_counter()
        with torch.inference_mode():
            probabilities = torch.softmax(model(images.to(device)) / temperature, dim=1).cpu()
        elapsed = (time.perf_counter() - started) * 1000 / len(batch_labels)
        latencies.extend([elapsed] * len(batch_labels))
        confidence, batch_predictions = probabilities.max(dim=1)
        for index, (label, prediction, score, path) in enumerate(
            zip(batch_labels.tolist(), batch_predictions.tolist(), confidence.tolist(), paths)
        ):
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            transformed = apply_corruption(image, scene)
            quality_ok, _ = assess_image_quality(transformed)
            rejected, reason = should_abstain(
                probabilities[index],
                quality_ok,
                confidence_threshold,
                margin_threshold,
            )
            labels.append(label)
            predictions.append(prediction)
            abstained.append(rejected)
            expected = scene in CRITICAL_SCENES
            expected_abstain.append(expected)
            critical.append(expected)
            row = {
                "scene": scene,
                "path": path,
                "label": label,
                "prediction": prediction,
                "confidence": round(score, 6),
                "abstained": rejected,
                "abstention_reason": reason or "",
                "correct": label == prediction,
            }
            rows.append(row)

    metrics = calculate_metrics(
        labels,
        predictions,
        abstained,
        expected_abstain=expected_abstain,
        critical_scene=critical,
    )
    result = {
        "samples": len(labels),
        "top1_accuracy": metrics.accuracy,
        "macro_accuracy": macro_accuracy(labels, predictions, len(checkpoint["class_names"])),
        "per_class_top1_accuracy": {
            checkpoint["class_names"][label]: sum(
                actual == predicted
                for actual, predicted in zip(labels, predictions)
                if actual == label
            )
            / labels.count(label)
            for label in sorted(set(labels))
        },
        "coverage": metrics.coverage,
        "selective_accuracy": metrics.selective_accuracy,
        "abstention_rate": metrics.abstention_rate,
        "abstention_correctness": metrics.abstention_correctness,
        "critical_scene_failure_rate": metrics.critical_scene_failure_rate,
        "mean_latency_ms_per_image": sum(latencies) / len(latencies) if latencies else 0.0,
    }
    return result, rows, latencies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate clean and synthetic corruption slices.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.limit_per_class < 0:
        raise ValueError("batch-size must be positive and limit-per-class cannot be negative")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    class_names, records = discover_dataset(args.data_root)
    if class_names != checkpoint["class_names"]:
        raise ValueError("Dataset classes do not match the checkpoint's saved class order")
    test_records = split_records(records, seed=args.seed)[2]
    if args.limit_per_class:
        selected: list = []
        seen: dict[int, int] = {}
        for record in test_records:
            count = seen.get(record.label, 0)
            if count < args.limit_per_class:
                selected.append(record)
                seen[record.label] = count + 1
        test_records = selected
    if not test_records:
        raise ValueError("No test records are available")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(checkpoint["architecture"], len(class_names)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    process = psutil.Process()
    rss_before = process.memory_info().rss
    scene_results: dict[str, dict[str, Any]] = {}
    failure_rows: list[dict[str, Any]] = []
    all_latencies: list[float] = []
    for scene in ("clean", *SYNTHETIC_SCENES):
        result, rows, latencies = evaluate_scene(
            model, test_records, scene, checkpoint, device, args.batch_size
        )
        scene_results[scene] = result
        all_latencies.extend(latencies)
        failure_rows.extend(
            {
                **row,
                "true_class": class_names[row["label"]],
                "predicted_class": class_names[row["prediction"]],
            }
            for row in rows
            if not row["correct"] and not row["abstained"]
        )
        print(
            f"scene={scene} accuracy={result['top1_accuracy']:.4f} "
            f"coverage={result['coverage']:.4f} "
            f"selective_accuracy={result['selective_accuracy']:.4f} "
            f"abstention_correctness={result['abstention_correctness']:.4f}"
        )

    clean_accuracy = scene_results["clean"]["top1_accuracy"]
    synthetic_accuracy = sum(
        scene_results[scene]["top1_accuracy"] for scene in SYNTHETIC_SCENES
    ) / len(SYNTHETIC_SCENES)
    critical_samples = sum(
        scene_results[scene]["samples"] for scene in CRITICAL_SCENES
    )
    critical_failures = sum(
        scene_results[scene]["critical_scene_failure_rate"]
        * scene_results[scene]["samples"]
        for scene in CRITICAL_SCENES
    )
    expected_total = scene_results["clean"]["samples"] + critical_samples
    expected_correct = scene_results["clean"]["abstention_correctness"] * scene_results["clean"][
        "samples"
    ]
    expected_correct += sum(
        scene_results[scene]["abstention_correctness"] * scene_results[scene]["samples"]
        for scene in CRITICAL_SCENES
    )
    abstention_correctness = expected_correct / expected_total if expected_total else 0.0
    report: dict[str, Any] = {
        "evidence_scope": (
            "Curated colour-tree test set and deterministic synthetic corruption proxies only. "
            "Not independent field-photo validation."
        ),
        "dataset_root": str(args.data_root.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "architecture": checkpoint["architecture"],
        "class_names": class_names,
        "test_samples_per_slice": len(test_records),
        "seed": args.seed,
        "scene_slices": scene_results,
        "baseline_values": {
            "field_condition_detection_accuracy_synthetic_mean_top1": synthetic_accuracy,
            "curated_versus_synthetic_gap_percentage_points": (
                clean_accuracy - synthetic_accuracy
            ) * 100,
            "abstention_correctness_clean_and_critical_proxies": abstention_correctness,
            "critical_scene_failure_rate": (
                critical_failures / critical_samples if critical_samples else 0.0
            ),
        },
        "resource_profile": {
            "device": str(device),
            "cpu_threads": torch.get_num_threads(),
            "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "checkpoint_bytes": args.checkpoint.stat().st_size,
            "mean_inference_ms_per_image": (
                sum(all_latencies) / len(all_latencies) if all_latencies else 0.0
            ),
            "process_rss_delta_bytes": process.memory_info().rss - rss_before,
        },
        "independent_field_validation": None,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"{args.checkpoint.stem}-report.json"
    failure_path = args.output_dir / f"{args.checkpoint.stem}-failure-log.csv"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with failure_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "scene",
            "path",
            "true_class",
            "predicted_class",
            "confidence",
            "abstained",
            "abstention_reason",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {fieldname: row[fieldname] for fieldname in fieldnames}
            for row in failure_rows
        )
    print(f"report={report_path}")
    print(f"accepted_misclassification_log={failure_path}")


if __name__ == "__main__":
    main()
