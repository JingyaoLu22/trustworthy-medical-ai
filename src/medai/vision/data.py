"""DermaMNIST loading. Reads any .npz that follows the MedMNIST key layout."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASS_NAMES = [
    "actinic keratoses",
    "basal cell carcinoma",
    "benign keratosis",
    "dermatofibroma",
    "melanoma",
    "melanocytic nevi",
    "vascular lesions",
]
MELANOMA = CLASS_NAMES.index("melanoma")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def build_transform(train: bool) -> transforms.Compose:
    steps: list = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if train:
        # Dermoscopy has no canonical "up", so flips and full rotations preserve the label.
        # Colour is diagnostic, so colour jitter stays mild.
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(180, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


def _unpacked(npz: Path, name: str) -> Path:
    """Write one array of the archive to a file of its own, which can be read piece by piece."""
    file = npz.with_name(f"{npz.stem}.{name}.npy")
    if not file.exists() or file.stat().st_mtime < npz.stat().st_mtime:
        partial = file.with_suffix(".partial")
        with np.load(npz) as arrays, open(partial, "wb") as out:
            np.save(out, arrays[name])
        partial.replace(file)
    return file


class DermaDataset(Dataset):
    def __init__(self, npz_path: str | Path, split: str, augment: bool = False):
        path = Path(npz_path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `medai vision-download` first.")
        with np.load(path) as f:
            self.labels = f[f"{split}_labels"].astype(int).reshape(-1)
        self.images_file = _unpacked(path, f"{split}_images")
        self.images = np.load(self.images_file, mmap_mode="r")
        self.transform = build_transform(augment)
        self.to_pil = transforms.ToPILImage()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.to_pil(self.images[i])), int(self.labels[i])

    # On a Mac every worker process gets a pickled copy of the dataset. Opening the file again
    # there means that one gigabyte of images is shared instead of copied.
    def __getstate__(self) -> dict:
        return {**self.__dict__, "images": None}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.images = np.load(self.images_file, mmap_mode="r")


def count_shared_images(npz_path: str | Path) -> dict[str, int]:
    """Count pixel-identical images that appear in two splits.

    Zero here is necessary, not sufficient: two photos of the same lesion differ in pixels.
    """
    with np.load(npz_path) as f:
        seen = {
            split: {sha256(image).digest() for image in f[f"{split}_images"]}
            for split in ("train", "val", "test")
        }
    return {
        "train_val": len(seen["train"] & seen["val"]),
        "train_test": len(seen["train"] & seen["test"]),
        "val_test": len(seen["val"] & seen["test"]),
    }


def make_loader(ds: Dataset, batch_size: int, workers: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        persistent_workers=workers > 0,  # on a Mac they take seconds to start
        pin_memory=torch.cuda.is_available(),
    )


def write_synthetic_npz(path: str | Path, n: int = 70, size: int = 32, seed: int = 0) -> Path:
    """Coloured blobs, one hue per class. For smoke tests only; it means nothing medically."""
    rng = np.random.default_rng(seed)
    hues = rng.integers(40, 215, (len(CLASS_NAMES), 3))
    yy, xx = np.mgrid[:size, :size]
    out = {}
    for split in ("train", "val", "test"):
        labels = np.arange(n) % len(CLASS_NAMES)
        images = rng.integers(200, 255, (n, size, size, 3)).astype(np.uint8)
        for i, c in enumerate(labels):
            cy, cx = rng.integers(size // 3, 2 * size // 3, 2)
            blob = (yy - cy) ** 2 + (xx - cx) ** 2 < (size // 4) ** 2
            images[i][blob] = np.clip(hues[c] + rng.integers(-10, 10, (blob.sum(), 3)), 0, 255)
        out[f"{split}_images"], out[f"{split}_labels"] = images, labels[:, None]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return path
