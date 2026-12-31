"""Grad-CAM for the CNN, attention rollout for the ViT, and a test of whether to believe them."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def grad_cam(model: nn.Module, x: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
    """Heatmaps in [0, 1], shape (B, H, W), for a ResNet's last block."""
    store: dict[str, torch.Tensor] = {}

    def keep(_module, _inputs, output):
        store["act"] = output

    handle = model.layer4[-1].register_forward_hook(keep)
    try:
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True))
            target = logits.argmax(dim=1) if target is None else target
            score = logits.gather(1, target[:, None]).sum()
            grads = torch.autograd.grad(score, store["act"])[0]
    finally:
        handle.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(dim=1)).detach()
    return _normalise_and_resize(cam, x.shape[-2:])


@torch.no_grad()
def attention_rollout(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Attention rollout (Abnar & Zuidema, 2020), shape (B, H, W). Class-agnostic by design."""
    maps: list[torch.Tensor] = []

    def ask_for_weights(_module, args, kwargs):
        return args, {**kwargs, "need_weights": True, "average_attn_weights": True}

    def keep(_module, _args, _kwargs, output):
        maps.append(output[1])

    handles = []
    for block in model.encoder.layers:
        attn = block.self_attention
        handles.append(attn.register_forward_pre_hook(ask_for_weights, with_kwargs=True))
        handles.append(attn.register_forward_hook(keep, with_kwargs=True))
    try:
        model(x)
    finally:
        for h in handles:
            h.remove()

    eye = torch.eye(maps[0].shape[-1], device=x.device)
    rollout = eye.expand_as(maps[0])
    for a in maps:
        rollout = (0.5 * a + 0.5 * eye) @ rollout
    patches = rollout[:, 0, 1:]
    side = int(patches.shape[1] ** 0.5)
    return _normalise_and_resize(patches.reshape(-1, side, side), x.shape[-2:])


def _normalise_and_resize(maps: torch.Tensor, size) -> torch.Tensor:
    lo = maps.amin(dim=(1, 2), keepdim=True)
    hi = maps.amax(dim=(1, 2), keepdim=True)
    maps = (maps - lo) / (hi - lo + 1e-8)
    return F.interpolate(maps[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]


def explain(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return grad_cam(model, x) if hasattr(model, "layer4") else attention_rollout(model, x)


@torch.no_grad()
def deletion_test(
    model: nn.Module, x: torch.Tensor, heat: torch.Tensor, fraction: float = 0.2, seed: int = 0
) -> dict:
    """Does hiding the highlighted region hurt the prediction more than hiding a random one?

    A heatmap that looks plausible but fails this comparison is decoration. The random control
    is the same mask, spatially shifted, so both remove the same number and shape of pixels.
    """
    probs = model(x).softmax(dim=1)
    conf, pred = probs.max(dim=1)

    k = max(1, int(fraction * heat[0].numel()))
    cutoff = heat.flatten(1).topk(k, dim=1).values[:, -1]
    mask = heat >= cutoff[:, None, None]
    rng = np.random.default_rng(seed)
    h, w = heat.shape[-2:]
    shifted = torch.stack(
        [
            m.roll(
                (int(rng.integers(h // 4, 3 * h // 4)), int(rng.integers(w // 4, 3 * w // 4))),
                (0, 1),
            )
            for m in mask
        ]
    )

    def drop(m: torch.Tensor) -> torch.Tensor:
        hidden = x.masked_fill(m[:, None], 0.0)  # 0 is the ImageNet mean after normalisation
        return conf - model(hidden).softmax(dim=1).gather(1, pred[:, None])[:, 0]

    top, control = drop(mask), drop(shifted)
    return {
        "n": len(x),
        "fraction_hidden": fraction,
        "confidence_drop_highlighted": float(top.mean()),
        "confidence_drop_random": float(control.mean()),
        "highlighted_worse_than_random": float((top > control).float().mean()),
    }
