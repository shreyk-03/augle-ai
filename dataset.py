"""COCO dataset, OpenCV preprocessing/augmentation and DataLoader helpers."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------- #
# Geometry helpers (shared with collect_and_annotate.py tests)
# --------------------------------------------------------------------------- #
def xywh_to_cxcywh(bbox: list[float], width: int, height: int) -> list[float]:
    x, y, w, h = bbox
    return [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]


def cxcywh_to_xywh(box: list[float], width: int, height: int) -> list[float]:
    cx, cy, w, h = box
    return [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height]


def clip_xywh(bbox: list[float], width: int, height: int) -> list[float] | None:
    x0 = float(np.clip(bbox[0], 0, width))
    y0 = float(np.clip(bbox[1], 0, height))
    x1 = float(np.clip(bbox[0] + bbox[2], 0, width))
    y1 = float(np.clip(bbox[1] + bbox[3], 0, height))
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
        return None
    return [x0, y0, x1 - x0, y1 - y0]


# --------------------------------------------------------------------------- #
# OpenCV preprocessing / augmentation
# --------------------------------------------------------------------------- #
class Compose:
    def __init__(self, ops: list) -> None:
        self.ops = ops

    def __call__(self, image: np.ndarray, boxes: list[list[float]]):
        for op in self.ops:
            image, boxes = op(image, boxes)
        return image, boxes


class RandomHorizontalFlip:
    def __init__(self, prob: float = 0.5, rng: random.Random | None = None) -> None:
        self.prob = prob
        self.rng = rng or random.Random()

    def __call__(self, image: np.ndarray, boxes: list[list[float]]):
        if self.rng.random() >= self.prob:
            return image, boxes
        h, w = image.shape[:2]
        flipped = cv2.flip(image, 1)
        new_boxes = []
        for x, y, bw, bh in boxes:
            new_boxes.append([w - (x + bw), y, bw, bh])
        return flipped, new_boxes


class RandomAffine:
    """Rotation + scale + translation with exact box corner transformation."""

    def __init__(self, degrees: float = 8.0, scale: tuple[float, float] = (0.9, 1.1),
                 translate: float = 0.05, border=cv2.BORDER_REFLECT_101,
                 rng: random.Random | None = None) -> None:
        self.degrees, self.scale, self.translate = degrees, scale, translate
        self.border = border
        self.rng = rng or random.Random()

    def __call__(self, image: np.ndarray, boxes: list[list[float]]):
        h, w = image.shape[:2]
        angle = self.rng.uniform(-self.degrees, self.degrees)
        factor = self.rng.uniform(*self.scale)
        tx = self.rng.uniform(-self.translate, self.translate) * w
        ty = self.rng.uniform(-self.translate, self.translate) * h
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, factor)
        matrix[:, 2] += (tx, ty)
        warped = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=self.border)
        ones = np.ones((len(boxes), 1), dtype=np.float32)
        if boxes:
            left = np.array([b[0] for b in boxes], dtype=np.float32)
            top = np.array([b[1] for b in boxes], dtype=np.float32)
            right = left + np.array([b[2] for b in boxes], dtype=np.float32)
            bottom = top + np.array([b[3] for b in boxes], dtype=np.float32)
            corners = np.stack([
                np.stack([left, top, ones[:, 0]], axis=1),
                np.stack([right, top, ones[:, 0]], axis=1),
                np.stack([right, bottom, ones[:, 0]], axis=1),
                np.stack([left, bottom, ones[:, 0]], axis=1),
            ])  # (4, N, 3)
            mapped = corners @ matrix.T  # (4, N, 2)
            xs, ys = mapped[..., 0], mapped[..., 1]
            new_boxes = []
            for i in range(len(boxes)):
                clipped = clip_xywh(
                    [xs[:, i].min(), ys[:, i].min(),
                     xs[:, i].max() - xs[:, i].min(), ys[:, i].max() - ys[:, i].min()],
                    w, h)
                if clipped is not None:
                    new_boxes.append(clipped)
            boxes = new_boxes
        else:
            boxes = []
        return warped, boxes


class RandomBrightnessContrast:
    def __init__(self, brightness: float = 0.15, contrast: float = 0.15,
                 rng: random.Random | None = None) -> None:
        self.brightness, self.contrast = brightness, contrast
        self.rng = rng or random.Random()

    def __call__(self, image: np.ndarray, boxes: list[list[float]]):
        alpha = 1.0 + self.rng.uniform(-self.contrast, self.contrast)
        beta = self.rng.uniform(-self.brightness, self.brightness) * 255.0
        out = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return out, boxes


class ResizeNormalize:
    """OpenCV resize to square + float32 normalisation, returns CHW tensor."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, image: np.ndarray, boxes: list[list[float]]):
        h, w = image.shape[:2]
        resized = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_AREA)
        sx, sy = self.size / w, self.size / h
        scaled = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        return tensor, scaled


def build_train_transform(size: int, seed: int) -> Compose:
    return Compose([
        RandomHorizontalFlip(0.5, random.Random(seed)),
        RandomAffine(rng=random.Random(seed + 1)),
        RandomBrightnessContrast(rng=random.Random(seed + 2)),
        ResizeNormalize(size),
    ])


def build_eval_transform(size: int) -> Compose:
    return Compose([ResizeNormalize(size)])


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CocoRobotDataset(Dataset):
    """Single-class objectness + bounding-box regression dataset.

    Each sample returns ``(image, target)`` where target holds:
      * ``boxes``  : float32 (N, 4) pixel xywh in the resized image
      * ``labels`` : int64 (N,) all zeros (single class)
      * ``obj``    : float32 scalar, 1.0 if the image contains an annotation
      * ``path``   : source file name (for logging only)
    """

    def __init__(self, coco_path: str | Path, images_root: str | Path, size: int = 128,
                 transform: Compose | None = None, indices: list[int] | None = None) -> None:
        coco_path = Path(coco_path)
        with coco_path.open("r", encoding="utf-8") as fh:
            coco = json.load(fh)
        self.images_root = Path(images_root)
        self.size = size
        self.transform = transform or build_eval_transform(size)
        self.images = coco["images"]
        self.categories = coco.get("categories", [])
        self.by_image: dict[int, list[list[float]]] = {}
        for ann in coco["annotations"]:
            self.by_image.setdefault(ann["image_id"], []).append(ann["bbox"])
        if indices is not None:
            self.images = [self.images[i] for i in indices]

    def __len__(self) -> int:
        return len(self.images)

    @property
    def num_with_boxes(self) -> int:
        return sum(1 for im in self.images if self.by_image.get(im["id"]))

    def __getitem__(self, index: int):
        im = self.images[index]
        path = self.images_root / im["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        boxes = [list(b) for b in self.by_image.get(im["id"], [])]
        image_t, boxes = self.transform(image, boxes)
        if not isinstance(image_t, torch.Tensor):
            raise TypeError("transform must return a tensor (use ResizeNormalize last)")
        boxes = [b for b in boxes if b[2] >= 1 and b[3] >= 1]
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.zeros(len(boxes), dtype=torch.long),
            "obj": torch.tensor(1.0 if boxes else 0.0, dtype=torch.float32),
            "path": im["file_name"],
        }
        return image_t, target


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    return {
        "images": images,
        "boxes": [b[1]["boxes"] for b in batch],
        "obj": torch.stack([b[1]["obj"] for b in batch]),
        "paths": [b[1]["path"] for b in batch],
    }


def split_indices(n: int, val_fraction: float = 0.2, seed: int = 42) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    n_val = max(1, int(round(n * val_fraction))) if n > 1 else 0
    return idx[n_val:], idx[:n_val]


def create_dataloaders(coco_path: str | Path, images_root: str | Path, size: int = 128,
                       batch_size: int = 8, val_fraction: float = 0.2, seed: int = 42,
                       num_workers: int = 0) -> tuple[DataLoader, DataLoader, CocoRobotDataset]:
    base = CocoRobotDataset(coco_path, images_root, size=size)
    train_idx, val_idx = split_indices(len(base), val_fraction, seed)
    train_ds = CocoRobotDataset(coco_path, images_root, size=size,
                                transform=build_train_transform(size, seed), indices=train_idx)
    val_ds = CocoRobotDataset(coco_path, images_root, size=size,
                              transform=build_eval_transform(size), indices=val_idx)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=num_workers,
                              drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=num_workers)
    return train_loader, val_loader, base


def iter_samples(loader: DataLoader) -> Iterator[dict]:
    yield from loader


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect dataset loading")
    parser.add_argument("--coco", default="data/annotations/instances.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    train_loader, val_loader, base = create_dataloaders(
        ROOT / args.coco, ROOT / args.images, size=args.size, batch_size=args.batch_size)
    batch = next(iter(train_loader))
    print(f"train batches={len(train_loader)} val batches={len(val_loader)} "
          f"images={len(base)} with_boxes={base.num_with_boxes}")
    print(f"image batch={tuple(batch['images'].shape)} dtype={batch['images'].dtype} "
          f"obj={batch['obj'].tolist()}")
