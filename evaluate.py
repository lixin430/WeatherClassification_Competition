"""Evaluate best_model.pth on the validation set and save detailed metrics."""

from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

import config as cfg
from dataset import build_transforms, create_imagefolder_dataset
from model import build_model
from utils import format_confusion_matrix, load_json, load_model_weights


@torch.inference_mode()
def main() -> None:
    """Main evaluation entry point."""
    cfg.ensure_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(cfg.BEST_MODEL_PATH)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run train.py first."
        )

    val_transform = build_transforms(cfg.IMAGE_SIZE, is_train=False)
    val_dataset = create_imagefolder_dataset(cfg.VAL_DIR, val_transform, "validation")

    if Path(cfg.CLASS_TO_IDX_PATH).exists():
        class_to_idx = load_json(Path(cfg.CLASS_TO_IDX_PATH))
    else:
        print("[Warning] class_to_idx.json not found. Using validation folder order.")
        class_to_idx = val_dataset.class_to_idx

    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    num_classes = len(class_names) if cfg.AUTO_DETECT_NUM_CLASSES else cfg.NUM_CLASSES

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        num_classes = int(checkpoint.get("num_classes", num_classes))
        model_name = checkpoint.get("model_name", cfg.MODEL_NAME)
    else:
        model_name = cfg.MODEL_NAME

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        use_pretrained=False,
        freeze_layers=0,
    ).to(device)
    load_model_weights(model, checkpoint_path, device)
    model.eval()

    loader_kwargs = {
        "batch_size": cfg.INFER_BATCH_SIZE,
        "shuffle": False,
        "num_workers": cfg.NUM_WORKERS,
        "pin_memory": cfg.PIN_MEMORY and device.type == "cuda",
    }
    if cfg.NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True
    val_loader = DataLoader(val_dataset, **loader_kwargs)

    criterion = nn.CrossEntropyLoss()
    amp_enabled = cfg.USE_AMP and device.type == "cuda"
    all_preds = []
    all_labels = []
    total_loss = 0.0
    total_count = 0

    for images, labels in val_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        total_count += images.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    labels_range = list(range(num_classes))
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    matrix = confusion_matrix(all_labels, all_preds, labels=labels_range)

    display_names = class_names
    if len(display_names) < num_classes:
        display_names = display_names + [str(idx) for idx in range(len(display_names), num_classes)]

    result_text = "\n".join(
        [
            "Weather Classification Evaluation",
            f"checkpoint: {cfg.BEST_MODEL_PATH}",
            f"device: {device}",
            f"val_loss: {total_loss / max(total_count, 1):.6f}",
            f"accuracy: {accuracy:.6f}",
            f"precision_macro: {precision:.6f}",
            f"recall_macro: {recall:.6f}",
            f"macro_f1: {macro_f1:.6f}",
            f"weighted_f1: {weighted_f1:.6f}",
            "",
            "Confusion Matrix:",
            format_confusion_matrix(matrix, display_names[:num_classes]),
            "",
        ]
    )

    Path(cfg.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.EVALUATE_RESULT_PATH).write_text(result_text, encoding="utf-8")
    print(result_text)
    print(f"Evaluation result saved to: {cfg.EVALUATE_RESULT_PATH}")


if __name__ == "__main__":
    main()
