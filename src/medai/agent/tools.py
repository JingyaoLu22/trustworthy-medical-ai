"""The tools the model can call. Arguments are validated, and every failure becomes a message that
the model can read, so a bad call never ends the conversation."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from medai.agent.knowledge import NoteIndex

log = logging.getLogger(__name__)

# Takes a photo id and returns {"decision", "confidence", "melanoma_alert"}, or raises.
Classifier = Callable[[str], dict]

PLAIN_NAMES = {
    "actinic keratoses": "actinic keratosis (sun damage)",
    "basal cell carcinoma": "basal cell carcinoma",
    "benign keratosis": "seborrheic keratosis or a similar harmless growth",
    "dermatofibroma": "dermatofibroma",
    "melanoma": "melanoma",
    "melanocytic nevi": "common mole",
    "vascular lesions": "blood vessel growth, such as a cherry angioma",
}


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClassifyArgs(_Args):
    pass  # The photo comes from the session, so the model cannot ask for someone else's.


class SearchArgs(_Args):
    query: str = Field(min_length=2, max_length=300, description="What to look up, in English.")


class ReferArgs(_Args):
    reason: str = Field(min_length=3, max_length=300, description="Why, in one sentence.")


TOOLS: dict[str, tuple[type[_Args], str]] = {
    "classify_lesion": (
        ClassifyArgs,
        "Run the photo checker on the photo that the person attached. Takes no arguments.",
    ),
    "search_notes": (
        SearchArgs,
        "Search the curated skin notes. Do this before you state a medical fact. Returns numbered "
        "notes to cite, like [1].",
    ),
    "refer_to_clinician": (
        ReferArgs,
        "Offer the person a referral to a clinician. Nothing is sent until the person agrees.",
    ),
}


def tool_specs() -> list[dict]:
    """Function schemas in the OpenAI format, which every LangChain chat model accepts."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": args.model_json_schema().get("properties", {}),
                    "required": args.model_json_schema().get("required", []),
                },
            },
        }
        for name, (args, description) in TOOLS.items()
    ]


@dataclass
class ToolResult:
    content: dict  # what the model reads
    summary: str  # what the person sees in the list of steps
    ok: bool = True
    update: dict = field(default_factory=dict)  # changes to the conversation state

    @property
    def text(self) -> str:
        return json.dumps(self.content, ensure_ascii=False)


def _failure(message: str, summary: str, **update) -> ToolResult:
    return ToolResult({"error": message}, summary, ok=False, update=update)


class Toolbox:
    def __init__(self, notes: NoteIndex, classify: Classifier | None = None):
        self.notes = notes
        self.classify = classify

    async def call(self, name: str, args: dict, state: dict) -> ToolResult:
        if name not in TOOLS:
            return _failure(f"There is no tool {name!r}. Use one of {list(TOOLS)}.", "Unknown tool")
        try:
            parsed = TOOLS[name][0].model_validate(args)
        except ValidationError as e:
            details = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            return _failure(f"Invalid arguments. {details}", "Invalid arguments")
        if isinstance(parsed, SearchArgs):
            return self._search(parsed, state)
        if isinstance(parsed, ReferArgs):
            return ToolResult(
                {"status": "The person will be asked after your reply. Nothing has been sent."},
                "Offered a referral",
                update={"model_referral": parsed.reason},
            )
        return await self._classify(state)

    def _search(self, args: SearchArgs, state: dict) -> ToolResult:
        found = self.notes.search(args.query)
        if not found:
            return ToolResult({"notes": [], "message": "The notes do not cover this."}, "No match")
        # A note keeps its number for the whole conversation, so old citations stay valid.
        passages = dict(state.get("passages") or {})
        number = {p["id"]: ref for ref, p in passages.items()}
        shown = []
        for note in found:
            ref = number.setdefault(note.id, str(len(passages) + 1))
            passages[ref] = {"id": note.id, "title": note.title, "sources": list(note.sources)}
            shown.append({"ref": int(ref), "title": note.title, "text": note.text})
        titles = ", ".join(note.title for note in found)
        return ToolResult({"notes": shown}, titles, update={"passages": passages})

    async def _classify(self, state: dict) -> ToolResult:
        if state.get("finding"):  # already done for this photo
            return ToolResult(describe(state["finding"]), "Used the earlier result")
        if not state.get("photo_id"):
            return _failure("No photo is attached.", "No photo attached")
        if state.get("photo_failed"):
            return _failure("The photo could not be analysed.", "Photo could not be analysed")
        if self.classify is None:
            message = "The photo checker is not available."
            return _failure(message, message.rstrip("."), photo_failed=True)
        try:
            # Inference is CPU work. In a thread it does not block other conversations.
            finding = await asyncio.to_thread(self.classify, state["photo_id"])
        except Exception:
            log.exception("classify_lesion failed")
            message = "The photo could not be analysed."
            return _failure(message, message.rstrip("."), photo_failed=True)
        content = describe(finding)
        return ToolResult(content, content["result"], update={"finding": finding})


def search_terms(message: str, finding: dict | None) -> str:
    """What to look up without a model: the photo's closest match, or else the question."""
    if finding and finding["decision"] != "refer":
        return PLAIN_NAMES.get(finding["decision"], finding["decision"])
    return message[:300]


def describe(finding: dict) -> dict:
    """The classifier's result in words that neither the model nor the person can over-read."""
    if finding["decision"] == "refer":
        result = "Not confident enough to name a match"
    else:
        name = PLAIN_NAMES.get(finding["decision"], finding["decision"])
        result = f"Closest match: {name}, {finding['confidence']:.0%} confidence"
    if finding.get("made_up"):
        result += ", made up for this demo"
    return {"result": result, "melanoma_alert": finding["melanoma_alert"], "is_diagnosis": False}
