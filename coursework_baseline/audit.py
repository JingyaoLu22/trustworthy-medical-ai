"""Re-analyse the saved outputs of the original coursework. No GPU, data or weights needed.

python coursework_baseline/audit.py
"""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from medai.metrics import mcnemar_exact, summarize_confusion
from medai.qa.data import audit_answer_key
from medai.vision.data import CLASS_NAMES

HERE = Path(__file__).parent


def true_accuracy_bounds(keys: list[str], preds: list[str]) -> tuple[float, float]:
    """What the shifted key still tells us about real accuracy.

    The bug mapped true A->A, B->A, C->B, D->C. So recorded B and C can be undone exactly,
    while a recorded A may have been A or B and can only be bounded.
    """
    certain = sum((k, p) in {("B", "C"), ("C", "D")} for k, p in zip(keys, preds, strict=True))
    possible = sum(k == "A" and p in "AB" for k, p in zip(keys, preds, strict=True))
    return certain / len(keys), (certain + possible) / len(keys)


def margin_over_always_a(keys: list[str], preds: list[str]) -> tuple[int, int]:
    """Bounds on (model correct - "always A" correct) on the true key.

    Exact when the model answered A to everything recorded as A, because there the two agree
    whatever the truth was.
    """
    certain = sum((k, p) in {("B", "C"), ("C", "D")} for k, p in zip(keys, preds, strict=True))
    differs = [p for k, p in zip(keys, preds, strict=True) if k == "A" and p != "A"]
    return certain - len(differs), certain + differs.count("B")


def letter_frequency_loss(keys: list[str]) -> float:
    """Training loss of a model that knows only how often each letter occurs.

    The target was four tokens: the letter, <end_of_turn>, a newline and <eos>. The last three
    never vary, so a trained model predicts them at almost no cost.
    """
    share = np.array(list(Counter(keys).values())) / len(keys)
    return float(-(share * np.log(share)).sum() / 4)


def main() -> dict:
    report: dict = {"vision": {}, "qa": {}}
    for name, cm in json.loads((HERE / "confusion_matrices.json").read_text()).items():
        report["vision"][name] = summarize_confusion(np.array(cm), CLASS_NAMES)

    rows = list(csv.DictReader(open(HERE / "qa_predictions.csv")))
    keys = [r["recorded_key"] for r in rows]
    report["qa"]["answer_key"] = audit_answer_key(keys)
    always_a = np.array([k == "A" for k in keys])
    for col in ("base_prediction", "lora_prediction"):
        preds = [r[col] for r in rows]
        correct = np.array([k == p for k, p in zip(keys, preds, strict=True)])
        report["qa"][col] = {
            "reported_accuracy": float(correct.mean()),
            "share_answering_A": preds.count("A") / len(preds),
            "p_value_vs_always_A": mcnemar_exact(always_a, correct),
            "true_accuracy_between": true_accuracy_bounds(keys, preds),
            "questions_ahead_of_always_A_on_true_key": margin_over_always_a(keys, preds),
        }
    log = [
        float(r["validation_loss"]) for r in csv.DictReader(open(HERE / "lora_training_log.csv"))
    ]
    rng = np.random.default_rng(0)
    resampled = [letter_frequency_loss(list(rng.choice(keys, len(keys)))) for _ in range(2000)]
    report["qa"]["lora_validation_loss"] = {
        "first": log[0],
        "best": min(log),
        "last": log[-1],
        "letter_frequencies_only": letter_frequency_loss(keys),
        "letter_frequencies_only_ci95": np.percentile(resampled, [2.5, 97.5]).tolist(),
    }
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
