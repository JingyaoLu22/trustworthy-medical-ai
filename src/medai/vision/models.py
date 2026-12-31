from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models


def build_model(
    arch: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3
) -> nn.Module:
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    elif arch == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT if pretrained else None)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    else:
        raise ValueError(f"Unknown arch {arch!r}; expected 'resnet18' or 'vit_b_16'")
    return model


def head_of(model: nn.Module) -> nn.Module:
    return model.fc if hasattr(model, "fc") else model.heads


def set_backbone_frozen(model: nn.Module, frozen: bool) -> None:
    head_ids = {id(p) for p in head_of(model).parameters()}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = not frozen


def set_train_mode(model: nn.Module, backbone_frozen: bool) -> None:
    """`model.train()`, except that a frozen backbone really stays frozen.

    `requires_grad=False` does not stop BatchNorm from updating its running statistics,
    so a "frozen" ResNet in train mode still drifts. Eval mode on the backbone prevents that.
    """
    model.train()
    if backbone_frozen:
        model.eval()
        head_of(model).train()


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"meta": meta, "state_dict": state}, path)


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[nn.Module, dict]:
    # weights_only=True: a checkpoint is data and must not be able to run code.
    blob = torch.load(path, map_location="cpu", weights_only=True)
    meta = blob["meta"]
    model = build_model(meta["arch"], len(meta["class_names"]), pretrained=False)
    model.load_state_dict(blob["state_dict"])
    return model.to(device).eval(), meta
