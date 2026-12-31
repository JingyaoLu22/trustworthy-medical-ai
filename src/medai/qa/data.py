"""MedMCQA loading with the two checks that would have caught the coursework bugs.

1. `cop` is 0-indexed. Reading it as 1-indexed shifts every key and silently merges A and B.
2. Dev and test must be disjoint. The published test split has no labels, so the published
   validation split is our test set and dev is carved out of train.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

LETTERS = "ABCD"


@dataclass(frozen=True)
class Item:
    id: str
    question: str
    options: tuple[str, str, str, str]
    answer: int  # 0-3
    explanation: str = ""

    @property
    def letter(self) -> str:
        return LETTERS[self.answer]


def parse_row(row: dict) -> Item:
    cop = row["cop"]
    # Fail rather than clamp: clamping is what hid the off-by-one.
    if not isinstance(cop, int) or not 0 <= cop <= 3:
        raise ValueError(f"cop must be an int in 0..3 (0-indexed), got {cop!r} for {row['id']}")
    options = (row["opa"], row["opb"], row["opc"], row["opd"])
    return Item(str(row["id"]), row["question"], options, cop, row.get("exp") or "")


def audit_answer_key(letters: Iterable[str], max_share: float = 0.40) -> dict:
    """Reject an answer key that no sane four-option exam would have."""
    counts = Counter(letters)
    n = sum(counts.values())
    share = {c: counts.get(c, 0) / n for c in LETTERS}
    problems = [f"option {c} is never correct" for c in LETTERS if counts.get(c, 0) == 0]
    top = max(share, key=share.get)
    if share[top] > max_share:
        problems.append(f"option {top} is correct {share[top]:.0%} of the time")
    return {"n": n, "share": share, "majority_baseline": share[top], "problems": problems}


def question_key(question: str) -> str:
    return re.sub(r"\W+", " ", question.lower()).strip()


def make_splits(
    train_pool: list[Item], test: list[Item], n_train: int, n_dev: int, corpus_size: int, seed: int
) -> dict[str, list[Item]]:
    """Disjoint train/dev/test plus a retrieval corpus, all de-duplicated by question text."""
    test_keys = {question_key(i.question) for i in test}
    pool, seen = [], set(test_keys)
    for item in train_pool:
        key = question_key(item.question)
        if key not in seen:
            seen.add(key)
            pool.append(item)
    order = np.random.default_rng(seed).permutation(len(pool))
    pool = [pool[i] for i in order]
    if len(pool) < n_dev + n_train:
        raise ValueError(f"Only {len(pool)} usable training questions")
    dev, rest = pool[:n_dev], pool[n_dev:]
    return {
        "train": rest[:n_train],
        "dev": dev,
        "test": test,
        "corpus": [i for i in rest if len(i.explanation) > 40][:corpus_size],
    }


def shuffle_options(item: Item, rng: np.random.Generator) -> Item:
    """Permute options so a model cannot gain anything from a positional prior."""
    order = rng.permutation(4)
    return replace(
        item,
        options=tuple(item.options[i] for i in order),
        answer=int(np.flatnonzero(order == item.answer)[0]),
    )


def build_prompt(item: Item, context: list[str] | None = None) -> str:
    parts = []
    if context:
        notes = "\n".join(f"[{i}] {c[:600]}" for i, c in enumerate(context, 1))
        parts.append(f"Reference notes (they may be irrelevant):\n{notes}")
    options = "\n".join(f"{c}: {o}" for c, o in zip(LETTERS, item.options, strict=True))
    parts.append(f"Question: {item.question}\n\n{options}")
    parts.append("Reply with the letter of the best option only.")
    return "\n\n".join(parts)


def load_medmcqa(n_train: int, n_dev: int, n_test: int, corpus_size: int, seed: int) -> dict:
    from datasets import load_dataset

    raw = load_dataset("openlifescienceai/medmcqa")

    def items(split: str) -> list[Item]:
        return [parse_row(r) for r in raw[split] if r["choice_type"] == "single"]

    test = items("validation")
    if n_test:
        keep = np.random.default_rng(seed).permutation(len(test))[:n_test]
        test = [test[i] for i in keep]
    splits = make_splits(items("train"), test, n_train, n_dev, corpus_size, seed)
    for name in ("train", "dev", "test"):
        audit = audit_answer_key(i.letter for i in splits[name])
        if audit["problems"]:
            raise ValueError(f"Suspicious answer key in {name}: {audit['problems']}")
    return splits
