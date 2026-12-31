"""The web app: a chat endpoint that streams what the agent does, and a plain prediction endpoint.

Start it with `medai serve`. See `Settings` for the environment variables.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID, uuid4

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from PIL import Image
from pydantic import BaseModel

from medai import __version__
from medai.agent.graph import Agent, NoPendingReferral
from medai.agent.knowledge import NoteIndex
from medai.agent.llm import load_llm
from medai.agent.referrals import ReferralStore
from medai.agent.tools import Toolbox
from medai.agent.tracing import setup_tracing
from medai.serve.settings import Settings
from medai.vision.predict import MAX_BYTES, BadImage, Predictor, read_image

log = logging.getLogger("medai.api")
STATIC = Path(__file__).parent / "static"
DISCLAIMER = "Research demo. Not a medical device and not medical advice."
# `made_up` makes `describe` say so in the reply, the steps, the page and the referral.
DEMO_FINDING = {"decision": "melanoma", "confidence": 0.71, "melanoma_alert": True, "made_up": True}
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
        "img-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
}


class PredictionOut(BaseModel):
    decision: str  # a class name, or "refer" when the model is not confident enough
    confidence: float
    probabilities: dict[str, float]
    melanoma_alert: bool
    heatmap_png_base64: str | None = None
    latency_ms: float
    disclaimer: str = DISCLAIMER


class ReferralAnswer(BaseModel):
    approve: bool


class PhotoStore:
    """Holds uploads in memory until they are analysed, and no longer than that."""

    def __init__(self, limit: int = 50):
        self.limit = limit
        self._photos: OrderedDict[str, Image.Image] = OrderedDict()

    def put(self, img: Image.Image) -> str:
        photo_id = uuid4().hex
        self._photos[photo_id] = img
        while len(self._photos) > self.limit:
            self._photos.popitem(last=False)
        return photo_id

    def take(self, photo_id: str) -> Image.Image:
        return self._photos.pop(photo_id)

    def __len__(self) -> int:
        return len(self._photos)


class TurnLimiter:
    """Two sliding windows over all visitors together. Enough for one process."""

    def __init__(self, per_minute: int, per_day: int, clock: Callable[[], float] = time.monotonic):
        self.limits = ((60, per_minute), (86_400, per_day))
        self.clock = clock
        self._times: deque[float] = deque()

    def allow(self) -> bool:
        now = self.clock()
        while self._times and now - self._times[0] >= 86_400:
            self._times.popleft()
        for seconds, limit in self.limits:
            if sum(now - t < seconds for t in self._times) >= limit:
                return False
        self._times.append(now)
        return True


def heatmap_png(img: Image.Image, heat: np.ndarray) -> str:
    base = np.asarray(img.resize(heat.shape[::-1])).astype(np.float32)
    red = np.zeros_like(base)
    red[..., 0] = 255
    alpha = 0.55 * heat[..., None]
    buf = io.BytesIO()
    Image.fromarray((base * (1 - alpha) + red * alpha).astype(np.uint8)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


async def _read_upload(upload: UploadFile) -> Image.Image:
    data = await upload.read(MAX_BYTES + 1)
    try:
        return await asyncio.to_thread(read_image, data)
    except BadImage as e:
        raise HTTPException(413 if e.too_large else 415, str(e)) from e


@asynccontextmanager
async def _conversations(data_dir: Path | None) -> AsyncIterator[Any]:
    if data_dir is None:
        yield InMemorySaver()
    else:
        async with AsyncSqliteSaver.from_conn_string(str(data_dir / "conversations.db")) as saver:
            yield saver


def create_app(settings: Settings | None = None, llm: BaseChatModel | None = None) -> FastAPI:
    config = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_tracing()
        photos = PhotoStore()
        predictor = Predictor(config.checkpoint) if config.checkpoint else None

        def classify(photo_id: str) -> dict:
            photo = photos.take(photo_id)
            return predictor(photo).finding() if predictor else dict(DEMO_FINDING)

        if config.data_dir:
            config.data_dir.mkdir(parents=True, exist_ok=True)
        referrals = ReferralStore(
            str(config.data_dir / "referrals.db") if config.data_dir else ":memory:"
        )
        async with _conversations(config.data_dir) as checkpointer:
            app.state.photos = photos
            app.state.predictor = predictor
            app.state.limiter = TurnLimiter(config.turns_per_minute, config.turns_per_day)
            app.state.agent = Agent(
                llm or load_llm(config.llm, config.llm_options),
                Toolbox(NoteIndex(), classify if predictor or config.demo else None),
                referrals,
                checkpointer=checkpointer,
                model_name=config.llm,
            )
            yield

    app = FastAPI(title="medai", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict:
        predictor = request.app.state.predictor
        return {
            "status": "ok",
            "version": __version__,
            "llm": config.llm,
            "classifier": predictor.meta["arch"] if predictor else "demo" if config.demo else None,
        }

    @app.post("/chat")
    async def chat(
        request: Request,
        message: Annotated[str, Form(min_length=1, max_length=2000)],
        conversation: Annotated[UUID | None, Form()] = None,
        photo: Annotated[UploadFile | None, File()] = None,
    ) -> StreamingResponse:
        """One turn, as server-sent events: conversation, step (several), reply, referral_offer."""
        state = request.app.state
        if not state.limiter.allow():
            raise HTTPException(429, "This demo is busy. Try again in a minute.")
        photo_id = state.photos.put(await _read_upload(photo)) if photo else None
        thread = str(conversation or uuid4())

        async def events() -> AsyncIterator[str]:
            yield _event({"type": "conversation", "id": thread})
            try:
                async for event in state.agent.turn(thread, message, photo_id):
                    yield _event(event)
            except Exception:
                log.exception("Turn failed")
                yield _event({"type": "error", "message": "Something broke. Send it again."})

        # Whole replies are sent, not single words: a reply is shown only after it was checked.
        headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

    @app.post("/chat/{conversation}/referral")
    async def answer_referral(request: Request, conversation: UUID, answer: ReferralAnswer) -> dict:
        try:
            return await request.app.state.agent.decide(str(conversation), answer.approve)
        except NoPendingReferral:
            raise HTTPException(409, "No referral is waiting for an answer.") from None

    @app.post("/predict")
    async def predict(
        request: Request, file: Annotated[UploadFile, File()], heatmap: bool = False
    ) -> PredictionOut:
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, "No classifier is loaded. Set MEDAI_CHECKPOINT.")
        start = time.perf_counter()
        img = await _read_upload(file)
        p = await asyncio.to_thread(predictor, img, heatmap)
        latency = (time.perf_counter() - start) * 1000
        log.info("predict latency_ms=%.1f", latency)  # nothing about the photo
        return PredictionOut(
            decision=p.decision,
            confidence=p.confidence,
            probabilities=p.probabilities,
            melanoma_alert=p.melanoma_alert,
            heatmap_png_base64=None if p.heatmap is None else heatmap_png(img, p.heatmap),
            latency_ms=latency,
        )

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def _event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
