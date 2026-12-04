"""Train a small from-scratch CNN detector on the curated robot-arm dataset.

IMPORTANT SCOPE: this model is **not a complete multi-object detector**. It
predicts exactly one objectness score and one bounding box per image (the
largest ground-truth box is used as the regression target during training). It
is a deliberately small CPU-friendly model that demonstrates a correct,
fully hand-written training stack: dataset, loop, loss, optimiser, scheduler,
early stopping and TensorBoard logging. No pretrained weights are used.

The network is a compact fully-convolutional backbone with two heads:
objectness (BCE) and one bounding box (normalised cx, cy, w, h regressed with a
custom generalised-IoU loss).

Usage
-----
    python train.py --epochs 12 --batch-size 8 --img-size 128
    python train.py --device cpu --epochs 2            # smoke test
    python train.py --epochs 1 --max-batches 2 \
        --log-path reports/_smoke/training_log.jsonl \
        --checkpoint reports/_smoke/best.pt \
        --runs-dir reports/_smoke/runs \
        --summary-path reports/_smoke/training_summary.json   # isolated smoke run
    tensorboard --logdir runs
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dataset import MEAN, STD, create_dataloaders, cxcywh_to_xywh

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"
CKPT_PATH = RUNS_DIR / "best_model.pt"
LOG_PATH = REPORTS_DIR / "training_log.jsonl"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Model: compact CNN from scratch
# --------------------------------------------------------------------------- #
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RobotArmCNN(nn.Module):
    """~0.87M parameter single-object detector trained from random initialisation.

    One objectness logit and one normalized (cx, cy, w, h) box per image.
    It cannot localize multiple arms in the same frame.
    """

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBlock(3, 32),    # 128 -> 64
            ConvBlock(32, 64),   # 64  -> 32
            ConvBlock(64, 128),  # 32  -> 16
            ConvBlock(128, 192), # 16  -> 8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(192, 128), nn.ReLU(inplace=True),
                                    nn.Dropout(0.2))
        self.obj_head = nn.Linear(128, 1)
        self.box_head = nn.Linear(128, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.shared(self.pool(self.backbone(x)))
        obj_logit = self.obj_head(feat).squeeze(-1)
        box = torch.sigmoid(self.box_head(feat))  # normalised cx, cy, w, h in [0,1]
        return obj_logit, box


# --------------------------------------------------------------------------- #
# Custom loss: BCE objectness + generalised IoU box regression
# --------------------------------------------------------------------------- #
def giou_loss(pred_xywh: torch.Tensor, target_xywh: torch.Tensor) -> torch.Tensor:
    """Differentiable 1 - GIoU for cxcywh tensors. Returns mean over batch."""
    p_x0 = pred_xywh[:, 0] - pred_xywh[:, 2] / 2
    p_y0 = pred_xywh[:, 1] - pred_xywh[:, 3] / 2
    p_x1 = pred_xywh[:, 0] + pred_xywh[:, 2] / 2
    p_y1 = pred_xywh[:, 1] + pred_xywh[:, 3] / 2
    t_x0 = target_xywh[:, 0] - target_xywh[:, 2] / 2
    t_y0 = target_xywh[:, 1] - target_xywh[:, 3] / 2
    t_x1 = target_xywh[:, 0] + target_xywh[:, 2] / 2
    t_y1 = target_xywh[:, 1] + target_xywh[:, 3] / 2

    inter_w = (torch.min(p_x1, t_x1) - torch.max(p_x0, t_x0)).clamp(min=0)
    inter_h = (torch.min(p_y1, t_y1) - torch.max(p_y0, t_y0)).clamp(min=0)
    inter = inter_w * inter_h
    area_p = (p_x1 - p_x0).clamp(min=0) * (p_y1 - p_y0).clamp(min=0)
    area_t = (t_x1 - t_x0).clamp(min=0) * (t_y1 - t_y0).clamp(min=0)
    union = area_p + area_t - inter + 1e-7
    iou = inter / union
    hull_w = (torch.max(p_x1, t_x1) - torch.min(p_x0, t_x0)).clamp(min=0)
    hull_h = (torch.max(p_y1, t_y1) - torch.min(p_y0, t_y0)).clamp(min=0)
    hull = hull_w * hull_h + 1e-7
    giou = iou - (hull - union) / hull
    return (1 - giou).mean()


class DetectionLoss(nn.Module):
    """Custom composite loss. Regression term only on images with a GT box."""

    def __init__(self, obj_weight: float = 1.0, box_weight: float = 2.0) -> None:
        super().__init__()
        self.obj_weight, self.box_weight = obj_weight, box_weight
        self.register_buffer("pos_weight", torch.tensor(1.5))

    def forward(self, obj_logit, pred_box, obj_target, target_box, has_box):
        obj_loss = F.binary_cross_entropy_with_logits(
            obj_logit, obj_target, pos_weight=self.pos_weight)
        if has_box.any():
            box_loss = giou_loss(pred_box[has_box], target_box[has_box])
        else:
            box_loss = torch.zeros((), device=pred_box.device)
        total = self.obj_weight * obj_loss + self.box_weight * box_loss
        return total, {"obj": float(obj_loss.detach()), "box": float(box_loss.detach()),
                       "total": float(total.detach())}


# --------------------------------------------------------------------------- #
# Custom optimiser and scheduler
# --------------------------------------------------------------------------- #
class MomentumSGD(torch.optim.Optimizer):
    """Classic SGD with momentum + decoupled-ish weight decay (PyTorch layout)."""

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.9,
                 weight_decay: float = 1e-4) -> None:
        if lr < 0 or momentum < 0 or weight_decay < 0:
            raise ValueError("lr, momentum and weight_decay must be non-negative")
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                      weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if wd:
                    grad = grad.add(p, alpha=wd)
                state = self.state[p]
                if "velocity" not in state:
                    state["velocity"] = torch.zeros_like(p)
                v = state["velocity"]
                v.mul_(mom).add_(grad)
                p.add_(v, alpha=-lr)
        return loss


class CosineWarmupScheduler:
    """Manual cosine decay with linear warmup, stepped once per epoch."""

    def __init__(self, base_lr: float, warmup_epochs: int, total_epochs: int,
                 min_lr: float = 1e-5) -> None:
        self.base_lr = base_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr

    def get_lr(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            return self.base_lr * (epoch + 1) / self.warmup_epochs
        progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs - 1)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1 + math.cos(math.pi * min(1.0, progress)))


class EarlyStopping:
    def __init__(self, patience: int = 4, min_delta: float = 1e-4) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best = math.inf
        self.counter = 0

    def step(self, value: float) -> bool:
        """Return True when training should stop."""
        if value < self.best - self.min_delta:
            self.best = value
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


# --------------------------------------------------------------------------- #
# Batch helpers
# --------------------------------------------------------------------------- #
def prepare_targets(batch, device, img_size: int):
    obj = batch["obj"].to(device)
    has_box = obj > 0.5
    boxes = torch.zeros(len(batch["boxes"]), 4, device=device)
    for i, box_tensor in enumerate(batch["boxes"]):
        if box_tensor.numel() == 0:
            continue
        # largest GT box represents the arm
        xywh = box_tensor[torch.argmax(box_tensor[:, 2] * box_tensor[:, 3])]
        x, y, w, h = xywh.tolist()
        boxes[i] = torch.tensor(
            [(x + w / 2) / img_size, (y + h / 2) / img_size,
             w / img_size, h / img_size], device=device)
    return obj, boxes, has_box


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * STD + MEAN
    return np.ascontiguousarray(np.clip(img * 255, 0, 255).astype(np.uint8))


def draw_prediction(image_rgb: np.ndarray, pred_box, color=(0, 220, 80)) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    x, y, bw, bh = cxcywh_to_xywh([float(v) for v in pred_box], w, h)
    p1 = (int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1)))
    p2 = (int(np.clip(x + bw, 0, w - 1)), int(np.clip(y + bh, 0, h - 1)))
    out = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(out, p1, p2, color, 2)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- #
# Epoch loops
# --------------------------------------------------------------------------- #
def run_epoch(model, loader, criterion, device, img_size, optimizer=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    totals = {"obj": 0.0, "box": 0.0, "total": 0.0}
    n = 0
    for step, batch in enumerate(loader):
        if max_batches and step >= max_batches:
            break
        images = batch["images"].to(device)
        obj_t, box_t, has_box = prepare_targets(batch, device, img_size)
        with torch.set_grad_enabled(training):
            obj_logit, pred_box = model(images)
            loss, parts = criterion(obj_logit, pred_box, obj_t, box_t, has_box)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        for k in totals:
            totals[k] += parts[k]
        n += 1
    return {k: v / max(1, n) for k, v in totals.items()}


@torch.no_grad()
def evaluate(model, loader, criterion, device, img_size):
    model.eval()
    totals = {"obj": 0.0, "box": 0.0, "total": 0.0}
    n = 0
    for batch in loader:
        images = batch["images"].to(device)
        obj_t, box_t, has_box = prepare_targets(batch, device, img_size)
        obj_logit, pred_box = model(images)
        _, parts = criterion(obj_logit, pred_box, obj_t, box_t, has_box)
        for k in totals:
            totals[k] += parts[k]
        n += 1
    return {k: v / max(1, n) for k, v in totals.items()}


def make_image_grid(model, loader, device, img_size, max_items=4):
    model.eval()
    batch = next(iter(loader))
    images = batch["images"].to(device)
    with torch.no_grad():
        obj_logit, pred_box = model(images)
    probs = torch.sigmoid(obj_logit)
    tiles = []
    for i in range(min(max_items, len(images))):
        tile = draw_prediction(denormalize(images[i]), pred_box[i])
        cv2.putText(tile, f"obj={probs[i]:.2f}", (5, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 60, 60), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    return np.vstack(rows)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the from-scratch robot arm CNN")
    parser.add_argument("--coco", default=str(ROOT / "data/augmented/instances.json"))
    parser.add_argument("--images", default=str(ROOT / "data/augmented"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None,
                        help="limit batches per epoch (smoke tests)")
    parser.add_argument("--log-path", default=str(LOG_PATH),
                        help="JSONL training log (auditor ingests this)")
    parser.add_argument("--checkpoint", default=str(CKPT_PATH))
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--summary-path", default=None,
                        help="default: <log-path dir>/training_summary.json")
    args = parser.parse_args(argv)

    log_path = Path(args.log_path)
    ckpt_path = Path(args.checkpoint)
    runs_dir = Path(args.runs_dir)
    summary_path = (Path(args.summary_path) if args.summary_path
                    else log_path.parent / "training_summary.json")

    set_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device))
    if not Path(args.coco).exists():
        raise SystemExit(f"Missing annotations at {args.coco}. Run collect_and_annotate.py first.")

    train_loader, val_loader, base = create_dataloaders(
        args.coco, args.images, size=args.img_size, batch_size=args.batch_size,
        seed=args.seed, num_workers=args.num_workers)
    print(f"[train] device={device} images={len(base)} (with boxes {base.num_with_boxes}) "
          f"train_batches={len(train_loader)} val_batches={len(val_loader)}")

    model = RobotArmCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = DetectionLoss().to(device)
    optimizer = MomentumSGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                            weight_decay=args.weight_decay)
    scheduler = CosineWarmupScheduler(args.lr, args.warmup_epochs, args.epochs)
    stopper = EarlyStopping(patience=args.patience)

    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(runs_dir / time.strftime("run_%Y%m%d_%H%M%S")))
    writer.add_text("config", json.dumps(vars(args), indent=2))
    print(f"[train] model params={n_params:,}")

    best = math.inf
    history = []
    log_path.write_text("", encoding="utf-8")  # fresh log for this run
    for epoch in range(args.epochs):
        lr = scheduler.get_lr(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        t0 = time.time()
        train_m = run_epoch(model, train_loader, criterion, device, args.img_size,
                            optimizer, args.max_batches)
        val_m = evaluate(model, val_loader, criterion, device, args.img_size)
        elapsed = time.time() - t0
        writer.add_scalars("loss", {"train": train_m["total"], "val": val_m["total"]}, epoch)
        writer.add_scalars("loss_parts", {"train_obj": train_m["obj"],
                                          "train_box": train_m["box"],
                                          "val_obj": val_m["obj"], "val_box": val_m["box"]},
                           epoch)
        writer.add_scalar("lr", lr, epoch)
        writer.add_scalar("epoch_seconds", elapsed, epoch)
        writer.add_image("predictions/val", make_image_grid(
            model, val_loader, device, args.img_size), epoch, dataformats="HWC")

        record = {"epoch": epoch + 1, "lr": round(lr, 6),
                  "train_total": round(train_m["total"], 4),
                  "train_obj": round(train_m["obj"], 4),
                  "train_box": round(train_m["box"], 4),
                  "val_total": round(val_m["total"], 4),
                  "val_obj": round(val_m["obj"], 4),
                  "val_box": round(val_m["box"], 4),
                  "seconds": round(elapsed, 2)}
        history.append(record)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "epoch", "device": str(device),
                                 "images": len(base), **record}) + "\n")
        print(f"[epoch {epoch + 1:02d}/{args.epochs}] lr={lr:.4f} "
              f"train={train_m['total']:.4f} val={val_m['total']:.4f} "
              f"({elapsed:.1f}s)")

        if val_m["total"] < best - 1e-4:
            best = val_m["total"]
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "epoch": epoch + 1,
                        "val_total": best, "args": vars(args)}, ckpt_path)
            writer.add_scalar("best_val", best, epoch)
        if stopper.step(val_m["total"]):
            print(f"[train] early stopping at epoch {epoch + 1} "
                  f"(patience {args.patience})")
            break

    summary = {"device": str(device), "params": n_params, "epochs_run": len(history),
               "best_val_total": round(best, 4), "history": history,
               "checkpoint": str(ckpt_path)}
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    writer.close()
    print(f"[train] best val={best:.4f} checkpoint={ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
