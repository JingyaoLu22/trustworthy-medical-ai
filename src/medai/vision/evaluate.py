"""Calibrate and pick thresholds on validation, then touch the test split once."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from medai.metrics import (
    balanced_accuracy,
    bootstrap_ci,
    confusion,
    expected_calibration_error,
    softmax,
    summarize_confusion,
    threshold_for_accuracy,
    threshold_for_sensitivity,
)
from medai.utils import pick_device, write_json
from medai.vision.data import IMAGE_SIZE, MELANOMA, DermaDataset, make_loader
from medai.vision.models import load_checkpoint, save_checkpoint
from medai.vision.train import predict_logits


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar that minimises validation NLL."""
    z, y = torch.tensor(logits, dtype=torch.float64), torch.tensor(labels)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.detach().exp().clamp(0.05, 20.0).item()


def binary_rates(flagged: np.ndarray, positive: np.ndarray) -> dict:
    return {
        "sensitivity": float(flagged[positive].mean()),
        "specificity": float((~flagged[~positive]).mean()),
        "flagged_fraction": float(flagged.mean()),
    }


@torch.no_grad()
def measure_latency(model, device: torch.device, runs: int = 30) -> dict:
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    times = []
    for i in range(runs + 5):
        start = time.perf_counter()
        model(x).cpu()  # .cpu() waits for the accelerator to finish
        if i >= 5:  # skip warm-up
            times.append((time.perf_counter() - start) * 1000)
    return {
        "device": device.type,
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def evaluate(
    ckpt: str | Path,
    data_path: str | Path,
    batch_size: int = 64,
    workers: int = 2,
    target_sensitivity: float = 0.90,
    target_kept_accuracy: float = 0.95,
) -> dict:
    device = pick_device()
    model, meta = load_checkpoint(ckpt, device)
    names = meta["class_names"]

    val_logits, val_y = predict_logits(
        model, make_loader(DermaDataset(data_path, "val"), batch_size, workers), device
    )
    temperature = fit_temperature(val_logits, val_y)
    val_probs = softmax(val_logits / temperature)
    mel_threshold = threshold_for_sensitivity(
        val_probs[:, MELANOMA], val_y == MELANOMA, target_sensitivity
    )
    abstain_threshold = threshold_for_accuracy(val_probs, val_y, target_kept_accuracy)

    logits, y = predict_logits(
        model, make_loader(DermaDataset(data_path, "test"), batch_size, workers), device
    )
    raw, probs = softmax(logits), softmax(logits / temperature)
    pred = probs.argmax(axis=1)
    kept = probs.max(axis=1) >= abstain_threshold
    is_mel = y == MELANOMA
    cm = confusion(y, pred, len(names))

    result = {
        "arch": meta["arch"],
        **summarize_confusion(cm, names),
        "accuracy_ci95": bootstrap_ci(lambda a, b: float((a == b).mean()), y, pred),
        "balanced_accuracy_ci95": bootstrap_ci(balanced_accuracy, y, pred),
        "calibration": {
            "temperature": temperature,
            "ece_before": expected_calibration_error(raw, y),
            "ece_after": expected_calibration_error(probs, y),
        },
        "melanoma_argmax": binary_rates(pred == MELANOMA, is_mel),
        "melanoma_alert": {
            "threshold": mel_threshold,
            "target_sensitivity_on_val": target_sensitivity,
            **binary_rates(probs[:, MELANOMA] >= mel_threshold, is_mel),
        },
        "abstention": {
            "threshold": abstain_threshold,
            "coverage": float(kept.mean()),
            "accuracy_when_answering": float((pred == y)[kept].mean()) if kept.any() else None,
        },
        "latency_single_image": measure_latency(model, device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "confusion_matrix": cm.tolist(),
    }
    out = Path(ckpt).parent
    write_json(out / "metrics.json", result)
    np.savez_compressed(out / "test_predictions.npz", logits=logits, labels=y)

    # Ship calibration and thresholds inside the checkpoint so serving cannot drift from eval.
    meta |= {
        "temperature": temperature,
        "melanoma_threshold": mel_threshold,
        "abstain_threshold": abstain_threshold,
    }
    save_checkpoint(ckpt, model, meta)
    return result
