import numpy as np
import pytest

from medai.config import QAConfig, load_config
from medai.qa.data import (
    Item,
    audit_answer_key,
    build_prompt,
    make_splits,
    parse_row,
    question_key,
    shuffle_options,
)
from medai.qa.retrieval import BM25, Dense, Retriever, reciprocal_rank_fusion

ROW = {"id": "x", "question": "Apo A-I is found in?", "opa": "LDL", "opb": "HDL",
       "opc": "VLDL", "opd": "Chylomicron", "cop": 1, "exp": "Apo A-I is part of HDL."}  # fmt: skip


def item(i: int, answer: int = 0, q: str | None = None) -> Item:
    note = f"A sufficiently long explanation about topic number {i}."
    return Item(str(i), q or f"Question {i}?", ("a", "b", "c", "d"), answer, note)


def test_answer_is_zero_indexed():
    """Regression test for the coursework bug: cop=1 is B (HDL), not A (LDL)."""
    parsed = parse_row(ROW)
    assert parsed.letter == "B" and parsed.options[parsed.answer] == "HDL"


@pytest.mark.parametrize("cop", [-1, 4, "1", None])
def test_bad_answers_raise_instead_of_being_clamped(cop):
    with pytest.raises(ValueError):
        parse_row(ROW | {"cop": cop})


def test_audit_flags_shifted_key():
    shifted = "A" * 53 + "B" * 26 + "C" * 21
    assert len(audit_answer_key(shifted)["problems"]) == 2
    assert audit_answer_key("ABCD" * 25)["problems"] == []


def test_splits_are_disjoint_even_with_reworded_punctuation():
    pool = [item(i) for i in range(50)] + [item(99, q="  question 100 ")]
    splits = make_splits(pool, [item(100)], n_train=20, n_dev=10, corpus_size=100, seed=0)
    keys = {k: {question_key(i.question) for i in v} for k, v in splits.items()}
    assert not keys["train"] & keys["dev"]
    assert not (keys["train"] | keys["dev"] | keys["corpus"]) & keys["test"]
    assert not keys["corpus"] & keys["dev"]


def test_shuffle_keeps_the_right_answer():
    rng = np.random.default_rng(0)
    original = parse_row(ROW)
    positions = set()
    for _ in range(40):
        s = shuffle_options(original, rng)
        assert s.options[s.answer] == "HDL"
        positions.add(s.answer)
    assert positions == {0, 1, 2, 3}


def test_prompt_contains_options_but_not_the_answer_note():
    text = build_prompt(parse_row(ROW))
    assert "B: HDL" in text and "part of HDL" not in text
    assert "[1] note" in build_prompt(parse_row(ROW), ["note"])


DOCS = ["insulin lowers blood glucose", "the femur is the longest bone",
        "warfarin inhibits vitamin K epoxide reductase"]  # fmt: skip


def test_bm25():
    index = BM25(DOCS)
    assert index.search("which drug inhibits vitamin K", 2)[0] == 2
    assert index.search("zzz", 2) == []


def test_bm25_prefers_rare_terms_and_shorter_docs():
    index = BM25(["heart heart valve", "heart", "heart kidney"])
    assert index.search("kidney heart", 1) == [2]


def test_dense_and_fusion():
    def encode(texts):
        return np.array([[t.count("bone"), t.count("insulin"), 0.1] for t in texts], float)

    assert Dense(DOCS, encode).search("bone", 1) == [1]
    assert reciprocal_rank_fusion([[0, 1], [1, 2]], 3) == [1, 0, 2]
    assert Retriever(DOCS, encode).search("longest bone", 1) == [DOCS[1]]


def test_shipped_config_loads():
    load_config(QAConfig, "configs/qa_gemma_lora.yaml")
