"""Pins the claims made about the original coursework in docs/POSTMORTEM.md."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).parents[1] / "coursework_baseline" / "audit.py"
spec = importlib.util.spec_from_file_location("baseline_audit", PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_vision_claims():
    vision = audit.main()["vision"]
    assert vision["vit_b_16"]["accuracy"] == pytest.approx(0.898, abs=5e-4)
    assert vision["vit_b_16"]["per_class"]["melanoma"]["recall"] == pytest.approx(152 / 223)
    assert vision["vit_b_16"]["majority_baseline"] == pytest.approx(0.669, abs=5e-4)
    assert vision["resnet18"]["balanced_accuracy"] == pytest.approx(0.746, abs=5e-4)


def test_qa_claims():
    qa = audit.main()["qa"]
    assert qa["answer_key"]["share"]["D"] == 0
    assert qa["answer_key"]["majority_baseline"] == 0.53
    assert qa["lora_prediction"]["share_answering_A"] == 0.94
    assert qa["lora_prediction"]["p_value_vs_always_A"] >= 0.5
    assert qa["lora_prediction"]["questions_ahead_of_always_A_on_true_key"] == (3, 3)


def test_lora_loss_never_beat_letter_frequencies():
    loss = audit.main()["qa"]["lora_validation_loss"]
    low, high = loss["letter_frequencies_only_ci95"]
    assert loss["letter_frequencies_only"] == pytest.approx(0.254, abs=5e-4)
    assert low < loss["best"] <= loss["last"] < high
