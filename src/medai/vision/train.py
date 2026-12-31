"""One training loop for both architectures, so the comparison is about the models."""

from __future__ import annotations

import csv
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from medai.config import VisionConfig
from medai.metrics import balanced_accuracy
from medai.utils import pick_device, seed_everything, write_json
from medai.vision.data import CLASS_NAMES, DermaDataset, make_loader
from medai.vision.models import (
    build_model,
    head_of,
    save_checkpoint,
    set_backbone_frozen,
    set_train_mode,
)

log = logging.getLogger(__name__)


def class_weights(labels: np.ndarray, n_classes: int, scheme: str) -> torch.Tensor | None:
    if scheme == "none":
        return None
    power = {"inverse": 1.0, "sqrt_inverse": 0.5}.get(scheme)
    if power is None:
        raise ValueError(f"Unknown class_weighting {scheme!r}")
    counts = np.maximum(np.bincount(labels, minlength=n_classes), 1)
    w = (counts.sum() / counts) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def lr_factor(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def build_optimizer(model: nn.Module, cfg: VisionConfig) -> torch.optim.Optimizer:
    # Both groups are registered up front, so unfreezing never touches the optimizer or schedule.
    head = list(head_of(model).parameters())
    head_ids = {id(p) for p in head}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": cfg.backbone_lr},
        {"params": head, "lr": cfg.head_lr},
    ]
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unknown optimizer {cfg.optimizer!r}")


@torch.no_grad()
def predict_logits(model: nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def backward_in_parts(model, criterion, x, y, size: int, scaler, amp: bool) -> torch.Tensor:
    """Add up the gradients of a batch, `size` images at a time. Returns the loss of the batch.

    `criterion` must sum. Dividing by the class weights of the whole batch then gives the weighted
    mean, so the result does not depend on `size`, only the memory does.
    """
    total = len(y) if criterion.weight is None else criterion.weight[y].sum()
    batch_loss = torch.zeros((), device=x.device)
    for part_x, part_y in zip(x.split(size), y.split(size), strict=True):
        with torch.autocast(x.device.type, enabled=amp):
            loss = criterion(model(part_x), part_y) / total
        scaler.scale(loss).backward()
        batch_loss += loss.detach()
    return batch_loss


def train(cfg: VisionConfig) -> Path:
    seed_everything(cfg.seed)
    device = pick_device()
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = DermaDataset(cfg.data_path, "train", augment=True)
    val_ds = DermaDataset(cfg.data_path, "val")
    train_loader = make_loader(train_ds, cfg.batch_size, cfg.num_workers, shuffle=True)
    val_loader = make_loader(val_ds, cfg.batch_size, cfg.num_workers)

    model = build_model(cfg.arch, len(CLASS_NAMES), cfg.pretrained, cfg.dropout).to(device)
    if cfg.micro_batch and any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
        raise ValueError("BatchNorm depends on the batch, so lower batch_size, not micro_batch")
    weights = class_weights(train_ds.labels, len(CLASS_NAMES), cfg.class_weighting)
    criterion = nn.CrossEntropyLoss(
        weight=None if weights is None else weights.to(device),
        label_smoothing=cfg.label_smoothing,
        reduction="sum",
    )
    optimizer = build_optimizer(model, cfg)
    steps = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, cfg.warmup_epochs * steps, cfg.epochs * steps)
    )
    # Mixed precision and copying in the background are for CUDA only. On Apple GPUs a background
    # copy can hand the model a batch whose memory is already being reused, without any error.
    cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    ckpt = out / "model.pt"
    log.info("Training %s on %s, %d images per epoch", cfg.arch, device, len(train_ds))
    best, best_epoch, history, start = -1.0, 0, [], time.time()
    for epoch in range(1, cfg.epochs + 1):
        frozen = epoch <= cfg.freeze_epochs
        set_backbone_frozen(model, frozen)
        set_train_mode(model, frozen)
        loss_sum = torch.zeros((), device=device)
        epoch_start = time.time()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=cuda), y.to(device, non_blocking=cuda)
            optimizer.zero_grad(set_to_none=True)
            size = cfg.micro_batch or len(y)
            loss = backward_in_parts(model, criterion, x, y, size, scaler, amp=cuda)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss * len(y)

        logits, labels = predict_logits(model, val_loader, device)
        pred = logits.argmax(axis=1)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum.item() / len(train_ds),
            "val_accuracy": float((pred == labels).mean()),
            "val_balanced_accuracy": balanced_accuracy(labels, pred),
        }
        history.append(row)
        scores = " ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch")
        took = time.time() - epoch_start
        log.info("epoch %d of at most %d: %s (%.0f s)", epoch, cfg.epochs, scores, took)

        # Balanced accuracy, not accuracy: two thirds of the images are moles, so plain
        # accuracy would happily pick a checkpoint that ignores rare, dangerous classes.
        if row["val_balanced_accuracy"] > best:
            best, best_epoch = row["val_balanced_accuracy"], epoch
            save_checkpoint(ckpt, model, {"arch": cfg.arch, "class_names": CLASS_NAMES})
        elif epoch - best_epoch >= cfg.patience:
            log.info("Early stop: no improvement for %d epochs", cfg.patience)
            break

    with open(out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    write_json(
        out / "train_run.json",
        {
            "config": asdict(cfg),
            "device": str(device),
            "torch": torch.__version__,
            "best_epoch": best_epoch,
            "best_val_balanced_accuracy": best,
            "seconds": round(time.time() - start, 1),
        },
    )
    return ckpt
