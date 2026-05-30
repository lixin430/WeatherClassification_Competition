"""Dataset and transform definitions for weather image classification."""

from pathlib import Path
from typing import List, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

import config as cfg


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def is_supported_image(path: Path) -> bool:
    """Return True if a file has a supported image extension."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def build_transforms(image_size: int, is_train: bool) -> transforms.Compose:
    """Build train or validation/test image transforms."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomResizedCrop(
                    image_size,
                    scale=(0.85, 1.0),
                    ratio=(0.9, 1.1),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.20,
                    contrast=0.20,
                    saturation=0.15,
                    hue=0.03,
                ),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize(cfg.NORMALIZE_MEAN, cfg.NORMALIZE_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(cfg.NORMALIZE_MEAN, cfg.NORMALIZE_STD),
        ]
    )


def _check_imagefolder(root_dir: Path, split_name: str) -> None:
    """Validate an ImageFolder split and raise clear errors when data is absent."""
    if not root_dir.exists():
        raise FileNotFoundError(
            f"{split_name} directory not found: {root_dir}. "
            f"Expected format: {root_dir}/class_name/image.jpg"
        )

    class_dirs = [path for path in root_dir.iterdir() if path.is_dir()]
    if not class_dirs:
        raise FileNotFoundError(
            f"No class folders found in {split_name} directory: {root_dir}. "
            "Expected ImageFolder format: split/class_name/image.jpg"
        )

    image_count = sum(
        1 for class_dir in class_dirs for path in class_dir.rglob("*") if is_supported_image(path)
    )
    if image_count == 0:
        raise FileNotFoundError(
            f"No supported images found in {split_name} directory: {root_dir}. "
            "Supported formats: jpg, jpeg, png, bmp."
        )


def create_imagefolder_dataset(
    root_dir: Path,
    transform: transforms.Compose,
    split_name: str,
) -> datasets.ImageFolder:
    """Create a torchvision ImageFolder dataset with competition-friendly checks."""
    _check_imagefolder(root_dir, split_name)
    return datasets.ImageFolder(root=str(root_dir), transform=transform)


class TestImageDataset(Dataset):
    """Dataset for unlabeled test images under a folder."""

    def __init__(self, root_dir: Path, transform: transforms.Compose) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform

        if not self.root_dir.exists():
            raise FileNotFoundError(
                f"Test directory not found: {self.root_dir}. "
                "Put test images directly under this folder or update TEST_DIR in config.py."
            )

        self.image_paths: List[Path] = sorted(
            path for path in self.root_dir.rglob("*") if is_supported_image(path)
        )
        if not self.image_paths:
            raise FileNotFoundError(
                f"No test images found in {self.root_dir}. "
                "Supported formats: jpg, jpeg, png, bmp."
            )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Tuple[object, str]:
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image)
        image_id = image_path.relative_to(self.root_dir).as_posix()
        return image_tensor, image_id
