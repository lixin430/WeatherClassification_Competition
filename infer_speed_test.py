"""Benchmark single-image and batch inference speed for best_model.pth."""

import time
from pathlib import Path

import torch

import config as cfg
from model import build_model
from utils import load_json, load_model_weights


def _sync_if_cuda(device: torch.device) -> None:
    """Synchronize CUDA kernels before reading wall-clock time."""
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def measure_average_time(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
) -> float:
    """Measure average inference time in seconds."""
    for _ in range(warmup if device.type == "cuda" else 2):
        _ = model(inputs)

    _sync_if_cuda(device)
    start = time.perf_counter()
    for _ in range(iters):
        _ = model(inputs)
    _sync_if_cuda(device)
    elapsed = time.perf_counter() - start
    return elapsed / max(iters, 1)


@torch.inference_mode()
def main() -> None:
    """Main inference-speed benchmark entry point."""
    cfg.ensure_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(cfg.BEST_MODEL_PATH)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run train.py first."
        )

    class_to_idx = load_json(Path(cfg.CLASS_TO_IDX_PATH))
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

    single_input = torch.randn(1, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, device=device)
    batch_input = torch.randn(
        cfg.SPEED_TEST_BATCH_SIZE,
        3,
        cfg.IMAGE_SIZE,
        cfg.IMAGE_SIZE,
        device=device,
    )

    single_time = measure_average_time(
        model,
        single_input,
        device,
        cfg.SPEED_TEST_WARMUP,
        cfg.SPEED_TEST_ITERS,
    )
    batch_time = measure_average_time(
        model,
        batch_input,
        device,
        cfg.SPEED_TEST_WARMUP,
        cfg.SPEED_TEST_ITERS,
    )

    single_fps = 1.0 / max(single_time, 1e-12)
    batch_fps = cfg.SPEED_TEST_BATCH_SIZE / max(batch_time, 1e-12)

    result_text = "\n".join(
        [
            "Weather Classification Inference Speed",
            f"checkpoint: {cfg.BEST_MODEL_PATH}",
            f"device: {device}",
            f"image_size: {cfg.IMAGE_SIZE}x{cfg.IMAGE_SIZE}",
            f"single_image_avg_time_ms: {single_time * 1000:.4f}",
            f"single_image_fps: {single_fps:.2f}",
            f"batch_size: {cfg.SPEED_TEST_BATCH_SIZE}",
            f"batch_avg_time_ms: {batch_time * 1000:.4f}",
            f"batch_fps: {batch_fps:.2f}",
            "",
        ]
    )

    Path(cfg.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.INFER_SPEED_PATH).write_text(result_text, encoding="utf-8")
    print(result_text)
    print(f"Inference speed result saved to: {cfg.INFER_SPEED_PATH}")


if __name__ == "__main__":
    main()
