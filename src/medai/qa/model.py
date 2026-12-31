"""LoRA fine-tuning and deterministic multiple-choice scoring."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from medai.config import QAConfig
from medai.metrics import bootstrap_ci
from medai.qa.data import (
    LETTERS,
    Item,
    audit_answer_key,
    build_prompt,
    load_medmcqa,
    shuffle_options,
)
from medai.utils import pick_device, seed_everything, write_json

log = logging.getLogger(__name__)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def letter_ids(tokenizer) -> list[int]:
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Each option letter must be a single token for logit scoring")
    return [i[0] for i in ids]


def encode_prompt(tokenizer, item: Item, context: list[str] | None = None) -> list[int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": build_prompt(item, context)}],
        tokenize=False,
        add_generation_prompt=True,
    )
    # The chat template already writes <bos>; adding special tokens here would double it.
    return tokenizer.encode(text, add_special_tokens=False)


def pad_batch(seqs: list[list[int]], pad_id: int) -> dict[str, torch.Tensor]:
    """Left-pad, so the answer sits at the same position in every row.

    That lets the model skip the logits it does not need. Gemma has 262k output tokens, so
    logits for every position of a batch would run to several gigabytes.
    """
    width = max(map(len, seqs))
    ids = torch.tensor([[pad_id] * (width - len(s)) + s for s in seqs])
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs])
    positions = (mask.cumsum(dim=1) - 1).clamp(min=0)
    return {"input_ids": ids, "attention_mask": mask, "position_ids": positions}


@torch.no_grad()
def score_items(model, tokenizer, items, contexts=None, batch_size: int = 32) -> np.ndarray:
    """P(A), P(B), P(C), P(D) from the next-token logits.

    No sampling and no regex over generated text, so results are repeatable and every
    question gets an answer.
    """
    model.eval()
    device = next(model.parameters()).device
    letters = torch.tensor(letter_ids(tokenizer), device=device)
    contexts = contexts or [None] * len(items)
    seqs = [encode_prompt(tokenizer, i, c) for i, c in zip(items, contexts, strict=True)]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))  # less padding per batch
    out = np.zeros((len(seqs), 4))
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = pad_batch([seqs[i] for i in idx], tokenizer.pad_token_id or 0)
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch, logits_to_keep=1).logits[:, -1, letters]
        out[idx] = logits.float().softmax(dim=-1).cpu().numpy()
    return out


def summarize_qa(items: list[Item], probs: np.ndarray) -> dict:
    gold = np.array([i.answer for i in items])
    pred = probs.argmax(axis=1)
    correct = pred == gold
    audit = audit_answer_key(i.letter for i in items)
    return {
        "n": len(items),
        "accuracy": float(correct.mean()),
        "accuracy_ci95": bootstrap_ci(lambda c: float(c.mean()), correct),
        # The number that exposes a model which has only learnt the most common letter.
        "majority_baseline": audit["majority_baseline"],
        "gold_share": audit["share"],
        "predicted_share": {c: float((pred == i).mean()) for i, c in enumerate(LETTERS)},
    }


def load_model(name_or_path: str, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    # With peft installed, from_pretrained resolves a LoRA adapter directory to base + adapter.
    model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype).to(device)
    return model, AutoTokenizer.from_pretrained(name_or_path)


class ChoiceDataset(torch.utils.data.Dataset):
    """Prompt plus the answer letter; only the letter contributes to the loss."""

    def __init__(self, items: list[Item], tokenizer, max_length: int):
        letters = letter_ids(tokenizer)
        self.rows = []
        for item in items:
            prompt = encode_prompt(tokenizer, item)
            if len(prompt) < max_length:  # drop, never truncate: truncation removes options
                self.rows.append(prompt + [letters[item.answer]])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> list[int]:
        return self.rows[i]


def collate(rows: list[list[int]], pad_id: int) -> dict:
    batch = pad_batch(rows, pad_id)
    # Two positions: the one that predicts the letter, and the letter it is compared with.
    labels = batch["input_ids"][:, -2:].clone()
    labels[:, 0] = -100
    return {**batch, "labels": labels, "logits_to_keep": 2}


def fine_tune(model, tokenizer, train: list[Item], dev: list[Item], cfg: QAConfig):
    from peft import LoraConfig, get_peft_model
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

    if cfg.shuffle_options:
        rng = np.random.default_rng(cfg.seed)
        train = [shuffle_options(i, rng) for i in train]
    part = cfg.micro_batch or cfg.batch_size
    if cfg.batch_size % part:
        raise ValueError("micro_batch must divide batch_size")
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(Path(cfg.output_dir) / "checkpoints"),
            num_train_epochs=cfg.epochs,
            per_device_train_batch_size=part,
            gradient_accumulation_steps=cfg.batch_size // part,
            per_device_eval_batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            lr_scheduler_type="cosine",
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            bf16=torch.cuda.is_available(),
            logging_steps=25,
            report_to="none",
            remove_unused_columns=False,
            seed=cfg.seed,
        ),
        train_dataset=ChoiceDataset(train, tokenizer, cfg.max_length),
        eval_dataset=ChoiceDataset(dev, tokenizer, cfg.max_length),
        data_collator=lambda rows: collate(rows, tokenizer.pad_token_id or 0),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )
    trainer.train()
    return trainer


def run_training(cfg: QAConfig) -> Path:
    seed_everything(cfg.seed)
    splits = load_medmcqa(cfg.n_train, cfg.n_dev, cfg.n_test, cfg.corpus_size, cfg.seed)
    model, tokenizer = load_model(cfg.model_name, pick_device())
    start = time.time()
    trainer = fine_tune(model, tokenizer, splits["train"], splits["dev"], cfg)
    out = Path(cfg.output_dir) / "adapter"
    trainer.model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    write_json(
        Path(cfg.output_dir) / "train_run.json",
        {
            "config": asdict(cfg),
            "seconds": round(time.time() - start, 1),
            "trainable_parameters": trainer.model.num_parameters(only_trainable=True),
            "log_history": trainer.state.log_history,
        },
    )
    return out


def run_evaluation(
    cfg: QAConfig, model_path: str, name: str, rag_k: int = 0, dense: bool = False
) -> dict:
    from medai.qa.retrieval import Retriever, sentence_encoder

    seed_everything(cfg.seed)
    splits = load_medmcqa(cfg.n_train, cfg.n_dev, cfg.n_test, cfg.corpus_size, cfg.seed)
    items, contexts = splits["test"], None
    if rag_k:
        docs = [i.explanation for i in splits["corpus"]]
        retriever = Retriever(docs, sentence_encoder() if dense else None)
        contexts = [retriever.search(f"{i.question} {' '.join(i.options)}", rag_k) for i in items]
    model, tokenizer = load_model(model_path, pick_device())
    probs = score_items(model, tokenizer, items, contexts)
    result = {"name": name, "model": model_path, "rag_k": rag_k, "dense": dense}
    result |= summarize_qa(items, probs)
    out = Path("runs/qa") / name
    write_json(out / "metrics.json", result)
    write_json(
        out / "predictions.json",
        {i.id: int(p == i.answer) for i, p in zip(items, probs.argmax(axis=1), strict=True)},
    )
    return result
