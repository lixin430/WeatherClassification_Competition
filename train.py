"""Train a weather image classification model and save the best checkpoint."""

from pathlib import Path
from typing import Dict, Tuple

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

import config as cfg
from dataset import build_transforms, create_imagefolder_dataset
from model import build_model
from utils import AverageMeter, save_checkpoint, save_json, seed_everything, setup_logger


def resolve_num_classes(class_to_idx: Dict[str, int], logger) -> int:
    """Resolve class count from config or the ImageFolder folder names."""
    detected_classes = len(class_to_idx)
    if cfg.AUTO_DETECT_NUM_CLASSES:
        logger.info("Auto detected num_classes=%d from training folders.", detected_classes)
        return detected_classes

    if cfg.NUM_CLASSES != detected_classes:
        logger.warning(
            "NUM_CLASSES=%d but training data has %d classes. "
            "The model will follow NUM_CLASSES from config.py.",
            cfg.NUM_CLASSES,
            detected_classes,
        )
    return cfg.NUM_CLASSES


def create_dataloaders() -> Tuple[object, object, DataLoader, DataLoader]:
    """Create train and validation datasets and loaders."""
    train_transform = build_transforms(cfg.IMAGE_SIZE, is_train=True)
    val_transform = build_transforms(cfg.IMAGE_SIZE, is_train=False)

    train_dataset = create_imagefolder_dataset(cfg.TRAIN_DIR, train_transform, "train")
    val_dataset = create_imagefolder_dataset(cfg.VAL_DIR, val_transform, "validation")

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError(
            "Train and validation class folders do not match. "
            f"train={train_dataset.class_to_idx}, val={val_dataset.class_to_idx}"
        )

    loader_kwargs = {
        "batch_size": cfg.BATCH_SIZE,
        "num_workers": cfg.NUM_WORKERS,
        "pin_memory": cfg.PIN_MEMORY and torch.cuda.is_available(),
    }
    if cfg.NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    return train_dataset, val_dataset, train_loader, val_loader


def build_criterion(train_dataset, num_classes: int, device: torch.device) -> nn.Module:
    """Create CrossEntropyLoss with optional label smoothing and class weights."""
    class_weights = None
    if cfg.USE_WEIGHTED_LOSS:
        targets = torch.tensor(train_dataset.targets, dtype=torch.long)
        counts = torch.bincount(targets, minlength=num_classes).float()
        class_weights = counts.sum() / (num_classes * counts.clamp(min=1.0))
        class_weights = class_weights.to(device)
        print(f"Using weighted loss. Class weights: {class_weights.detach().cpu().tolist()}")

    return nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=cfg.LABEL_SMOOTHING,
    )


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    """Run one training epoch."""
    model.train()
    loss_meter = AverageMeter()

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_meter.update(loss.item(), images.size(0))

    return loss_meter.avg


@torch.inference_mode()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
) -> Tuple[float, float, float]:
    """Evaluate loss, accuracy, and macro F1 on the validation set."""
    model.eval()
    loss_meter = AverageMeter()
    all_preds = []
    all_labels = []

    for images, labels in val_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)
        loss_meter.update(loss.item(), images.size(0))
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return loss_meter.avg, accuracy, macro_f1


def main() -> None:
    """Main training entry point."""
    cfg.ensure_directories()
    seed_everything(cfg.SEED)
    logger = setup_logger(Path(cfg.TRAIN_LOG_PATH))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    logger.info("Training config: model=%s, image_size=%d, batch_size=%d, epochs=%d",
                cfg.MODEL_NAME, cfg.IMAGE_SIZE, cfg.BATCH_SIZE, cfg.EPOCHS)

    train_dataset, _, train_loader, val_loader = create_dataloaders()
    class_to_idx = train_dataset.class_to_idx
    num_classes = resolve_num_classes(class_to_idx, logger)
    save_json(class_to_idx, Path(cfg.CLASS_TO_IDX_PATH))
    logger.info("Saved class_to_idx to %s", cfg.CLASS_TO_IDX_PATH)

    model = build_model(
        model_name=cfg.MODEL_NAME,
        num_classes=num_classes,
        use_pretrained=cfg.USE_PRETRAINED,
        freeze_layers=cfg.FREEZE_BACKBONE_LAYERS,
    ).to(device)

    criterion = build_criterion(train_dataset, num_classes, device)
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(cfg.EPOCHS, 1), eta_min=cfg.MIN_LR)

    amp_enabled = cfg.USE_AMP and device.type == "cuda"
    scaler = GradScaler(enabled=amp_enabled)

    best_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, cfg.EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp_enabled
        )
        val_loss, val_acc, val_macro_f1 = validate(
            model, val_loader, criterion, device, amp_enabled
        )
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        logger.info(
            "Epoch [%d/%d] train_loss=%.5f val_loss=%.5f val_acc=%.5f "
            "val_macro_f1=%.5f lr=%.8f",
            epoch,
            cfg.EPOCHS,
            train_loss,
            val_loss,
            val_acc,
            val_macro_f1,
            lr,
        )

        save_checkpoint(
            Path(cfg.LAST_MODEL_PATH),
            model,
            optimizer,
            scheduler,
            epoch,
            best_f1,
            num_classes,
            cfg.MODEL_NAME,
            class_to_idx,
        )

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_epoch = epoch
            patience_counter = 0
            save_checkpoint(
                Path(cfg.BEST_MODEL_PATH),
                model,
                optimizer,
                scheduler,
                epoch,
                best_f1,
                num_classes,
                cfg.MODEL_NAME,
                class_to_idx,
            )
            logger.info("New best model saved to %s. best_macro_f1=%.5f",
                        cfg.BEST_MODEL_PATH, best_f1)
        else:
            patience_counter += 1

        if patience_counter >= cfg.EARLY_STOPPING_PATIENCE:
            logger.info(
                "Early stopping triggered at epoch %d. Best epoch=%d, best_macro_f1=%.5f",
                epoch,
                best_epoch,
                best_f1,
            )
            break

    logger.info("Training finished. Best epoch=%d, best_macro_f1=%.5f", best_epoch, best_f1)
    print(f"Training finished. Best macro F1: {best_f1:.5f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
