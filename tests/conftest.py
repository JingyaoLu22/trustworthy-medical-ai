from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from medai.agent.graph import Agent
from medai.agent.knowledge import NoteIndex
from medai.agent.tools import Toolbox

MOLE = {"decision": "melanocytic nevi", "confidence": 0.93, "melanoma_alert": False}
ALERT = {"decision": "melanoma", "confidence": 0.71, "melanoma_alert": True}


def use(name: str, **args: Any) -> AIMessage:
    """A model message that calls one tool."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}])


class ScriptedModel(BaseChatModel):
    """Plays a fixed list of replies, good or bad. The last one repeats forever."""

    script: list[Any]
    seen: list[list[Any]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:  # type: ignore[override]
        return self

    def _generate(self, messages: list, *args: Any, **kwargs: Any) -> ChatResult:
        self.seen.append(messages)
        reply = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            reply = AIMessage(reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.fixture
def make_agent():
    def make(*script: Any, finding: dict | Exception | None = None, **options: Any) -> Agent:
        def classify(photo_id: str) -> dict:
            if isinstance(finding, Exception):
                raise finding
            assert finding is not None
            return finding

        options = {"checkpointer": InMemorySaver(), "attempts": 1} | options
        toolbox = Toolbox(NoteIndex(), classify if finding else None)
        model = script[0] if isinstance(script[0], BaseChatModel) else None
        return Agent(model or ScriptedModel(script=list(script), seen=[]), toolbox, **options)

    return make


async def run(agent: Agent, message: str, photo: str | None = None, thread: str = "t") -> dict:
    """Run one turn and collect its events."""
    events = [e async for e in agent.turn(thread, message, photo)]
    offers = [e for e in events if e["type"] == "referral_offer"]
    return {
        "reply": next(e for e in events if e["type"] == "reply"),
        "steps": [e for e in events if e["type"] == "step"],
        "offer": offers[0] if offers else None,
    }
