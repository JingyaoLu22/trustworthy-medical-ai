"""Typed configs loaded from YAML. Unknown keys fail loudly instead of being ignored."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import TypeVar

import yaml

T = TypeVar("T")


@dataclass
class VisionConfig:
    arch: str = "resnet18"
    data_path: str = "data/dermamnist_224.npz"
    output_dir: str = "runs/resnet18"
    pretrained: bool = True
    epochs: int = 30
    batch_size: int = 64
    micro_batch: int = 0  # work through a batch in parts of this size to save memory; 0 = at once
    num_workers: int = 2
    optimizer: str = "adamw"
    head_lr: float = 1e-3
    backbone_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_epochs: int = 1
    freeze_epochs: int = 1
    dropout: float = 0.3
    class_weighting: str = "sqrt_inverse"  # none | sqrt_inverse | inverse
    label_smoothing: float = 0.0
    patience: int = 8
    seed: int = 42


@dataclass
class QAConfig:
    model_name: str = "google/gemma-3-270m-it"
    output_dir: str = "runs/gemma_lora"
    n_train: int = 10_000
    n_dev: int = 1_000
    n_test: int = 0  # 0 = the full labelled test split
    corpus_size: int = 50_000
    shuffle_options: bool = True
    max_length: int = 512
    epochs: int = 3
    batch_size: int = 16
    micro_batch: int = 0  # as above; it must divide batch_size
    learning_rate: float = 1e-4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 42


def load_config(cls: type[T], path: str | Path) -> T:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown keys in {path}: {sorted(unknown)}")
    return cls(**raw)
