"""Predict labels for unlabeled test images and create outputs/submission.csv."""

import csv
from pathlib import Path

import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

import config as cfg
from dataset import TestImageDataset, build_transforms
from model import build_model
from utils import load_json, load_model_weights


def _label_from_index(pred_index: int, idx_to_class: dict[int, str]) -> str:
    """Convert model output index to the configured submission label."""
    if cfg.PREDICT_LABEL_MODE == "index":
        return str(pred_index)
    return idx_to_class.get(pred_index, str(pred_index))


@torch.inference_mode()
def main() -> None:
    """Main prediction entry point."""
    cfg.ensure_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(cfg.BEST_MODEL_PATH)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run train.py first."
        )

    class_to_idx = load_json(Path(cfg.CLASS_TO_IDX_PATH))
    idx_to_class = {int(index): name for name, index in class_to_idx.items()}
    num_classes = len(class_to_idx) if cfg.AUTO_DETECT_NUM_CLASSES else cfg.NUM_CLASSES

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

    test_transform = build_transforms(cfg.IMAGE_SIZE, is_train=False)
    test_dataset = TestImageDataset(Path(cfg.TEST_DIR), test_transform)

    loader_kwargs = {
        "batch_size": cfg.INFER_BATCH_SIZE,
        "shuffle": False,
        "num_workers": cfg.NUM_WORKERS,
        "pin_memory": cfg.PIN_MEMORY and device.type == "cuda",
    }
    if cfg.NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True
    test_loader = DataLoader(test_dataset, **loader_kwargs)

    amp_enabled = cfg.USE_AMP and device.type == "cuda"
    rows = []
    for images, image_ids in test_loader:
        images = images.to(device, non_blocking=True)
        with autocast(enabled=amp_enabled):
            logits = model(images)
            if cfg.USE_TTA:
                flipped_logits = model(torch.flip(images, dims=[3]))
                logits = (logits + flipped_logits) / 2.0

        preds = logits.argmax(dim=1).cpu().tolist()
        for image_id, pred_index in zip(image_ids, preds):
            rows.append(
                {
                    "image": image_id,
                    "label": _label_from_index(int(pred_index), idx_to_class),
                }
            )

    Path(cfg.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    with Path(cfg.SUBMISSION_PATH).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved submission file: {cfg.SUBMISSION_PATH}")
    print(f"Total predicted images: {len(rows)}")


if __name__ == "__main__":
    main()
