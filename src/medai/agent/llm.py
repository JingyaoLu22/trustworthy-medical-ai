"""Language models. Any LangChain chat model works; `offline` needs no key and no download."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

PHOTO_WAITING = "A photo is attached and has not been analysed yet."


def load_llm(spec: str, options: dict[str, Any] | None = None) -> BaseChatModel:
    """`offline`, or `provider:model` such as `ollama:qwen3:8b` or `anthropic:claude-haiku-5-5`."""
    if spec == "offline":
        return OfflineModel()
    from langchain.chat_models import init_chat_model

    return init_chat_model(spec, **(options or {}))


class OfflineModel(BaseChatModel):
    """Fixed rules instead of a language model: analyse, search once, quote the best note.

    It makes the app run without a key, and it is the baseline that a real model has to beat.
    It never offers a referral, so any referral in its runs comes from the safety rules.
    """

    @property
    def _llm_type(self) -> str:
        return "offline-rules"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> BaseChatModel:  # type: ignore[override]
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        question = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        done = {m.name: m for m in messages[question:] if isinstance(m, ToolMessage)}
        photo_waiting = PHOTO_WAITING in str(messages[0].content)
        if photo_waiting and "classify_lesion" not in done:
            reply = _tool_call("classify_lesion", {})
        elif "search_notes" not in done:
            match = re.search(r"Closest match: ([^,(]+)", str(done.get("classify_lesion", "")))
            query = match[1] if match else str(messages[question].content)[:300]
            reply = _tool_call("search_notes", {"query": query})
        else:
            reply = AIMessage(self._answer(done))
        return ChatResult(generations=[ChatGeneration(message=reply)])

    @staticmethod
    def _answer(done: dict[str | None, ToolMessage]) -> str:
        parts = []
        if "classify_lesion" in done:
            photo = json.loads(str(done["classify_lesion"].content))
            found = photo.get("result")
            parts.append(f"{found}. This is not a diagnosis." if found else photo["error"])
        notes = json.loads(str(done["search_notes"].content)).get("notes")
        if notes:
            sentences = re.split(r"(?<=[.!?])\s+", notes[0]["text"])
            parts.append(f"{' '.join(sentences[:2])} [{notes[0]['ref']}]")
        else:
            parts.append(
                "My notes do not cover that. I can only help with questions about skin, in English."
            )
        return " ".join(parts)


def _tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}])
