from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from PIL import Image
from torchvision import transforms

from .calibration import choose_confidence_threshold, fit_temperature
from .config import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_DATA_ROOT,
    DEFAULT_CONFIDENCE_THRESHOLD,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    SUPPORTED_ARCHITECTURES,
)
from .data import LeafDataset, discover_dataset, split_records
from .image_utils import square_pad
from .metrics import macro_accuracy
from .models import build_model


def square_pad_for_training(image: Image.Image) -> Image.Image:
    return square_pad(image, IMAGE_SIZE)


def add_sensor_noise(image: torch.Tensor) -> torch.Tensor:
    noise_scale = torch.empty((), dtype=image.dtype, device=image.device).uniform_(
        0.0, 28 / 255
    )
    return (image + torch.randn_like(image) * noise_scale).clamp(0.0, 1.0)


def make_loader(
    records: list,
    batch_size: int,
    training: bool,
    workers: int,
) -> DataLoader:
    operations: list = [transforms.Lambda(square_pad_for_training)]
    if training:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=(0.35, 1.7),
                            contrast=(0.65, 1.5),
                            saturation=(0.75, 1.25),
                        )
                    ],
                    p=0.8,
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=11, sigma=(0.1, 3.0))], p=0.25
                ),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
        ]
    )
    if training:
        operations.append(transforms.RandomApply([add_sensor_noise], p=0.25))
    operations.append(transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD))
    if training:
        operations.append(
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12), ratio=(0.3, 3.3))
        )
    dataset = LeafDataset(records, transform=transforms.Compose(operations))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for images, labels, _paths in loader:
            logits_list.append(model(images.to(device)).cpu())
            labels_list.append(labels)
    return torch.cat(logits_list), torch.cat(labels_list)


def create_optimizer(
    model: nn.Module,
    learning_rate: float,
    pretrained: bool,
) -> torch.optim.Optimizer:
    if not pretrained:
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    backbone_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("classifier.")
    ]
    classifier_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("classifier.")
    ]
    if not classifier_parameters:
        raise ValueError("Pretrained model must expose classifier parameters")
    return torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": learning_rate},
            {"params": classifier_parameters, "lr": learning_rate * 10},
        ],
        weight_decay=1e-4,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight tomato-leaf classifier.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--architecture", choices=SUPPORTED_ARCHITECTURES, default="mobilenet_v3_small"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--target-selective-error", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.workers < 0
        or (args.learning_rate is not None and args.learning_rate <= 0)
        or args.patience < 1
        or args.min_delta < 0
    ):
        raise ValueError(
            "epochs and batch-size must be positive; workers cannot be negative; "
            "learning-rate and patience must be positive; min-delta cannot be negative"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    class_names, records = discover_dataset(args.data_root)
    train_records, validation_records, _test_records = split_records(records, seed=args.seed)
    train_loader = make_loader(train_records, args.batch_size, True, args.workers)
    validation_loader = make_loader(validation_records, args.batch_size, False, args.workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.architecture, len(class_names), pretrained=args.pretrained).to(device)
    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = 1e-4 if args.pretrained else 1e-3
    optimizer = create_optimizer(model, learning_rate, args.pretrained)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
        min_lr=1e-6,
    )
    class_counts = torch.bincount(
        torch.tensor([record.label for record in train_records]),
        minlength=len(class_names),
    )
    class_weights = len(train_records) / (len(class_names) * class_counts.float())
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    best_macro_accuracy = -1.0
    best_accuracy = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    epochs_trained = 0
    training_history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        epochs_trained = epoch
        model.train()
        running_loss = 0.0
        running_correct = 0
        seen = 0
        for images, labels, _paths in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach()) * labels.size(0)
            running_correct += int((logits.detach().argmax(dim=1) == labels).sum())
            seen += labels.size(0)

        validation_logits, validation_labels = collect_logits(model, validation_loader, device)
        validation_accuracy = float(
            (validation_logits.argmax(dim=1) == validation_labels).float().mean()
        )
        validation_loss = float(
            criterion(validation_logits.to(device), validation_labels.to(device))
        )
        validation_macro_accuracy = macro_accuracy(
            validation_labels.tolist(),
            validation_logits.argmax(dim=1).tolist(),
            len(class_names),
        )
        print(
            f"epoch={epoch}/{args.epochs} "
            f"train_loss={running_loss / seen:.4f} "
            f"train_accuracy={running_correct / seen:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"validation_accuracy={validation_accuracy:.4f} "
            f"validation_macro_accuracy={validation_macro_accuracy:.4f} "
            f"learning_rate={optimizer.param_groups[0]['lr']:.2e} "
            f"classifier_learning_rate="
            f"{optimizer.param_groups[-1]['lr']:.2e}"
        )
        training_history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / seen,
                "train_accuracy": running_correct / seen,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "validation_macro_accuracy": validation_macro_accuracy,
            }
        )
        scheduler.step(validation_macro_accuracy)
        if validation_macro_accuracy > best_macro_accuracy + args.min_delta:
            best_macro_accuracy = validation_macro_accuracy
            best_accuracy = validation_accuracy
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(
                    f"early_stopping=1 epoch={epoch} "
                    f"best_epoch={best_epoch} patience={args.patience}"
                )
                break

    if best_state is None:
        raise RuntimeError("Training completed without a best checkpoint")
    model.load_state_dict(best_state)
    validation_logits, validation_labels = collect_logits(model, validation_loader, device)
    temperature = fit_temperature(validation_logits, validation_labels)
    confidence_threshold = choose_confidence_threshold(
        validation_logits,
        validation_labels,
        temperature,
        target_error=args.target_selective_error,
        fallback=DEFAULT_CONFIDENCE_THRESHOLD,
    )

    checkpoint = {
        "state_dict": best_state,
        "architecture": args.architecture,
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "image_mean": IMAGE_MEAN,
        "image_std": IMAGE_STD,
        "temperature": temperature,
        "confidence_threshold": confidence_threshold,
        "margin_threshold": 0.08,
        "seed": args.seed,
        "pretrained": args.pretrained,
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
        "early_stopping_patience": args.patience,
        "validation_accuracy": best_accuracy,
        "validation_macro_accuracy": best_macro_accuracy,
        "validation_loss": training_history[best_epoch - 1]["validation_loss"],
        "training_history": training_history,
        "validation_selective_error_target": args.target_selective_error,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.architecture}.pt"
    torch.save(checkpoint, output_path)
    print(
        f"checkpoint={output_path} validation_accuracy={best_accuracy:.4f} "
        f"temperature={temperature:.3f} confidence_threshold={confidence_threshold:.3f}"
    )


if __name__ == "__main__":
    main()
