"""Runs the real LoRA training and scoring code on a tiny random Gemma. No downloads."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

from medai import cli  # noqa: E402
from medai.config import QAConfig  # noqa: E402
from medai.qa.data import Item, build_prompt  # noqa: E402
from medai.qa.model import (  # noqa: E402
    collate,
    encode_prompt,
    fine_tune,
    letter_ids,
    load_model,
    score_items,
    summarize_qa,
)
from medai.report import compare_runs  # noqa: E402


def make_items(n: int, seed: int) -> list[Item]:
    """The right option is always the word 'yes', so the task is learnable."""
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        answer = int(rng.integers(4))
        options = tuple("yes" if j == answer else "no" for j in range(4))
        items.append(Item(str(i), f"q {i % 5}", options, answer))
    return items


@pytest.fixture
def tiny():
    words = {"<pad>": 0, "<unk>": 1, "<bos>": 2}
    pre = pre_tokenizers.Whitespace()
    for text in [build_prompt(i) for i in make_items(20, 0)] + ["A B C D"]:
        for w, _ in pre.pre_tokenize_str(text):
            words.setdefault(w, len(words))
    core = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
    core.pre_tokenizer = pre
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", unk_token="<unk>", bos_token="<bos>"
    )
    tok.chat_template = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"
    transformers.set_seed(0)
    model = transformers.Gemma3ForCausalLM(
        transformers.Gemma3TextConfig(
            vocab_size=len(words),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            pad_token_id=0,
            bos_token_id=2,
            eos_token_id=0,
        )  # fmt: skip
    )
    return model, tok


def test_scores_do_not_depend_on_batching(tiny):
    model, tok = tiny
    items = make_items(7, 1)
    contexts = [["no yes"] * (i % 3) for i in range(7)]
    a = score_items(model, tok, items, contexts, batch_size=1)
    b = score_items(model, tok, items, contexts, batch_size=7)
    assert a.shape == (7, 4) and np.allclose(a.sum(axis=1), 1)
    assert np.allclose(a, b, atol=1e-4)


def test_scores_match_a_plain_forward_pass(tiny):
    model, tok = tiny
    items = make_items(5, 3)
    contexts = [["no yes"] * (i % 3) for i in range(5)]
    model.eval()
    for item, ctx, got in zip(
        items, contexts, score_items(model, tok, items, contexts), strict=True
    ):
        ids = torch.tensor([encode_prompt(tok, item, ctx)])
        full = model(input_ids=ids).logits[0, -1, letter_ids(tok)].softmax(-1)
        assert np.allclose(got, full.detach().numpy(), atol=1e-4)


def test_loss_covers_only_the_answer_letter(tiny):
    model, _ = tiny
    model.eval()
    rows = [[5, 6, 7], [2, 8, 9, 10, 11], [8, 9]]
    want = [
        -model(input_ids=torch.tensor([r[:-1]])).logits[0, -1].log_softmax(-1)[r[-1]] for r in rows
    ]
    assert model(**collate(rows, pad_id=0)).loss.item() == pytest.approx(
        torch.stack(want).mean().item(), abs=1e-4
    )


def test_unneeded_logits_are_never_computed(tiny):
    """Regression test: logits for every position exhaust a 16 GB GPU with Gemma's vocabulary."""
    model, tok = tiny
    positions = []
    model.lm_head.register_forward_hook(lambda _m, _i, out: positions.append(out.shape[1]))
    score_items(model, tok, make_items(3, 0))
    model(**collate([[5, 6, 7], [8, 9]], pad_id=0))
    assert positions == [1, 2]


def test_lora_training_round_trip(tiny, tmp_path):
    model, tok = tiny
    model.save_pretrained(tmp_path / "base")
    tok.save_pretrained(tmp_path / "base")
    model, tok = load_model(str(tmp_path / "base"), next(model.parameters()).device)
    cfg = QAConfig(output_dir=str(tmp_path / "run"), epochs=1, batch_size=8, learning_rate=1e-2)
    items = make_items(64, 2)
    trainer = fine_tune(model, tok, items, items[:16], cfg)
    trainable = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)

    trained = score_items(trainer.model, tok, items[:16])
    trainer.model.save_pretrained(tmp_path / "adapter")
    tok.save_pretrained(tmp_path / "adapter")
    again, tok2 = load_model(str(tmp_path / "adapter"), next(trainer.model.parameters()).device)
    assert np.allclose(trained, score_items(again, tok2, items[:16]), atol=1e-4)
    assert summarize_qa(items[:16], trained)["n"] == 16


def test_compare_runs(tmp_path):
    for name, preds in {"a": {"1": 0, "2": 1}, "b": {"1": 1, "2": 1}, "c": {"9": 1}}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "predictions.json").write_text(json.dumps(preds))
    assert compare_runs(tmp_path / "a", tmp_path / "b")["difference"] == 0.5
    with pytest.raises(ValueError):
        compare_runs(tmp_path / "a", tmp_path / "c")


def fake_medmcqa(n_train: int, n_validation: int):
    """Same columns and answer encoding as the real dataset; the right option is always 'yes'."""
    datasets = pytest.importorskip("datasets")

    def split(n: int, seed: int):
        rows = []
        for i, item in enumerate(make_items(n, seed)):
            a, b, c, d = item.options
            kind = "multi" if i % 10 == 0 else "single"
            note = f"Explanation {seed} {i}, long enough to be kept in the retrieval corpus."
            rows.append(
                {"id": f"{seed}-{i}", "question": f"q {seed} {i}", "opa": a, "opb": b, "opc": c,
                 "opd": d, "cop": item.answer, "choice_type": kind, "exp": note}
            )  # fmt: skip
        answer = datasets.ClassLabel(names=["a", "b", "c", "d"])
        return datasets.Dataset.from_list(rows).cast_column("cop", answer)

    return datasets.DatasetDict(train=split(n_train, 0), validation=split(n_validation, 1))


def test_whole_pipeline_learns_a_learnable_task(tiny, tmp_path, monkeypatch):
    """Every QA command in the README, in order. A LoRA that cannot learn this is broken."""
    import datasets

    model, tok = tiny
    monkeypatch.chdir(tmp_path)
    fake = fake_medmcqa(1500, 200)
    monkeypatch.setattr(datasets, "load_dataset", lambda _name: fake)
    model.save_pretrained("base")
    tok.save_pretrained("base")
    Path("qa.yaml").write_text(
        "model_name: base\noutput_dir: runs/gemma_lora\nn_train: 1000\nn_dev: 100\n"
        "epochs: 6\nbatch_size: 16\nlearning_rate: 1.0e-2\n"
    )
    Path("README.md").write_text("<!-- results:start -->\n<!-- results:end -->\n")
    cfg = ["--config", "qa.yaml"]
    cli.main(["qa-train", *cfg])
    cli.main(["qa-eval", *cfg, "--name", "base"])
    cli.main(["qa-eval", *cfg, "--name", "base-rag", "--rag", "2"])
    cli.main(["qa-eval", *cfg, "--name", "lora", "--model", "runs/gemma_lora/adapter"])
    cli.main(["report"])

    result = {
        p.parent.name: json.loads(p.read_text()) for p in Path("runs/qa").glob("*/metrics.json")
    }
    assert {r["n"] for r in result.values()} == {180}  # single-choice questions only
    assert result["lora"]["accuracy"] > 0.9 > 0.5 > result["base"]["accuracy"]
    assert compare_runs("runs/qa/base", "runs/qa/lora")["mcnemar_p"] < 0.001
    assert "| lora |" in Path("README.md").read_text()
