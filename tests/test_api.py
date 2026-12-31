import base64
import io
import json
import re
from uuid import uuid4

import pytest
import torch
from conftest import ScriptedModel
from fastapi.testclient import TestClient
from PIL import Image

from medai.serve import api
from medai.serve.settings import Settings
from medai.vision import predict
from medai.vision.data import CLASS_NAMES
from medai.vision.models import build_model, save_checkpoint

META = {"arch": "resnet18", "class_names": CLASS_NAMES, "temperature": 1.5,
        "abstain_threshold": 0.0, "melanoma_threshold": 0.0}  # fmt: skip


@pytest.fixture
def client(tmp_path):
    """Start the app with a random classifier. Keyword arguments change its thresholds."""
    opened = []

    def start(settings: dict | None = None, llm=None, classifier=True, **meta) -> TestClient:
        torch.manual_seed(0)
        path = tmp_path / "model.pt"
        kept = {k: v for k, v in (META | meta).items() if v is not None}
        save_checkpoint(path, build_model("resnet18", 7, pretrained=False), kept)
        config = Settings(checkpoint=str(path) if classifier else None, **(settings or {}))
        c = TestClient(api.create_app(config, llm))
        opened.append(c.__enter__())
        return c

    yield start
    for c in opened:
        c.__exit__(None, None, None)


def image(fmt: str = "PNG", size=(50, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 120, 100)).save(buf, fmt)
    return buf.getvalue()


def chat(c: TestClient, message: str, photo: bytes | None = None, conversation=None) -> dict:
    data = {"message": message} | ({"conversation": conversation} if conversation else {})
    response = c.post("/chat", data=data, files={"photo": photo} if photo else None)
    assert response.status_code == 200, response.text
    events = [json.loads(x.removeprefix("data: ")) for x in response.text.split("\n\n") if x]
    return {e["type"]: e for e in events}  # the last event of each type


# --- Predictions ----------------------------------------------------------------------------------


def test_predict(client):
    c = client()
    body = c.post("/predict?heatmap=true", files={"file": image("JPEG")}).json()
    assert body["decision"] in CLASS_NAMES and body["melanoma_alert"] is True
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-4)
    assert base64.b64decode(body["heatmap_png_base64"]).startswith(b"\x89PNG")


def test_refers_when_unsure(client):
    c = client(abstain_threshold=1.0)
    assert c.post("/predict", files={"file": image()}).json()["decision"] == "refer"


def test_bad_uploads(client, monkeypatch):
    c = client()
    for data in (b"not an image", image("GIF"), image()[:60], b""):
        assert c.post("/predict", files={"file": data}).status_code == 415
        assert c.post("/chat", data={"message": "x"}, files={"photo": data}).status_code == 415
    monkeypatch.setattr(predict, "MAX_PIXELS", 100)
    assert c.post("/predict", files={"file": image()}).status_code == 413
    monkeypatch.setattr(predict, "MAX_BYTES", 10)
    assert c.post("/predict", files={"file": image()}).status_code == 413


def test_refuses_uncalibrated_checkpoint(client):
    with pytest.raises(RuntimeError, match="vision-eval"):
        client(temperature=None)


# --- Chat -----------------------------------------------------------------------------------------


def test_chat_with_photo_and_referral(client):
    c = client()  # its thresholds make every photo raise a melanoma alert
    first = chat(c, "What is this?", image())
    assert first["reply"]["photo"]["melanoma_alert"] is True
    assert first["referral_offer"]["message"] == "What is this?"
    assert len(c.app.state.photos) == 0  # deleted once analysed

    url = f"/chat/{first['conversation']['id']}/referral"
    assert c.post(url, json={"approve": True}).json() == {"status": "sent", "number": 1}
    assert c.post(url, json={"approve": True}).status_code == 409

    second = chat(c, "What SPF should I use?", conversation=first["conversation"]["id"])
    assert second["conversation"] == first["conversation"]
    assert second["reply"]["citations"][0]["sources"][0].startswith("https://")


def test_works_without_a_classifier(client):
    c = client(classifier=False)
    assert c.get("/health").json()["classifier"] is None
    assert c.post("/predict", files={"file": image()}).status_code == 503
    assert chat(c, "What is this?", image())["referral_offer"]["reasons"] == [
        "The photo could not be analysed."
    ]


def test_demo_mode_always_says_that_the_photo_result_is_made_up(client):
    c = client({"demo": True}, classifier=False)
    assert c.get("/health").json()["classifier"] == "demo"
    events = chat(c, "What is this?", image())
    assert "made up for this demo" in events["reply"]["text"]
    assert "made up for this demo" in events["reply"]["photo"]["result"]
    assert "made up for this demo" in events["referral_offer"]["photo"]["result"]
    assert c.post("/predict", files={"file": image()}).status_code == 503


def test_demo_mode_never_replaces_a_real_classifier(client):
    c = client({"demo": True})
    assert c.get("/health").json()["classifier"] == "resnet18"
    assert "made up" not in str(chat(c, "What is this?", image()))


def test_the_examples_on_the_page_get_complete_answers(client):
    """They are the first thing that a visitor clicks, usually without a language model."""
    c = client({"demo": True}, classifier=False)
    examples = re.findall(r'<button type="button">(.+?)</button>', c.get("/").text)
    photo = {"What is this? It has grown since summer.": c.get("/static/sample.jpg").content}
    replies = {e: chat(c, e, photo.get(e))["reply"] for e in examples}
    assert len(replies) == 4 and all(r["citations"] for r in replies.values())
    signs = replies["What are the warning signs of melanoma?"]["text"]
    for sign in ("Asymmetry", "Border", "Color", "Diameter", "Evolving"):
        assert sign in signs


def test_conversations_can_outlive_the_process(client, tmp_path):
    settings = {"data_dir": tmp_path / "data"}
    offer = chat(client(settings), "My mole is bleeding")
    url = f"/chat/{offer['conversation']['id']}/referral"
    assert client(settings).post(url, json={"approve": True}).json()["status"] == "sent"


def test_a_crash_becomes_an_error_event(client):
    c = client(llm=ScriptedModel(script=["Hello"]))
    c.app.state.agent.toolbox.notes = None
    c.app.state.agent.llm.script = [""]  # an empty reply leads to the notes, which are gone
    assert "error" in chat(c, "Hi")


def test_input_limits(client):
    c = client({"turns_per_minute": 2})
    assert c.post("/chat", data={"message": ""}).status_code == 422
    assert c.post("/chat", data={"message": "x" * 2001}).status_code == 422
    assert c.post("/chat", data={"message": "x", "conversation": "../etc"}).status_code == 422
    assert c.post(f"/chat/{uuid4()}/referral", json={"approve": True}).status_code == 409
    chat(c, "Hi"), chat(c, "Hi")
    assert c.post("/chat", data={"message": "Hi"}).status_code == 429


def test_turn_limiter_windows():
    now = [0.0]
    limiter = api.TurnLimiter(per_minute=2, per_day=3, clock=lambda: now[0])
    assert [limiter.allow() for _ in range(3)] == [True, True, False]
    now[0] = 61
    assert [limiter.allow() for _ in range(2)] == [True, False]  # the daily limit is reached
    now[0] = 86_401
    assert limiter.allow()


def test_photo_store_is_bounded():
    store = api.PhotoStore(limit=2)
    ids = [store.put(Image.new("RGB", (1, 1))) for _ in range(3)]
    assert len(store) == 2
    with pytest.raises(KeyError):
        store.take(ids[0])


def test_page_has_a_strict_content_policy(client):
    c = client(classifier=False)
    page = c.get("/")
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert "<script>" not in page.text and "style=" not in page.text
    for path in ("app.js", "app.css", "atkinson-400.woff2", "icon.svg", "sample.jpg"):
        assert c.get(f"/static/{path}").status_code == 200


def test_settings_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDAI_LLM", "ollama:qwen3:8b")
    monkeypatch.setenv("MEDAI_LLM_OPTIONS", '{"temperature": 0}')
    monkeypatch.setenv("MEDAI_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MEDAI_TURNS_PER_DAY", "7")
    s = Settings.from_env()
    assert (s.llm, s.llm_options, s.data_dir) == ("ollama:qwen3:8b", {"temperature": 0}, tmp_path)
    assert (s.turns_per_day, s.turns_per_minute, s.checkpoint) == (7, 20, None)
