"""The agent loop.

    begin -> think <-> act        the model picks tools until it has an answer
               |  ^
               v  | (at most twice)
             review -> respond -> confirm (waits for the person) -> end

`think` is the only step that uses a language model. `review` applies the safety rules to every
draft, also when the model failed. `confirm` pauses until the person accepts or declines a referral.
"""

from __future__ import annotations

import asyncio
import logging
import operator
import re
import time
from collections.abc import AsyncIterator, Callable
from typing import Annotated, Any, TypedDict, cast
from weakref import WeakValueDictionary

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer, Command, interrupt

from medai.agent import policy
from medai.agent.prompts import CORRECTION, system_prompt
from medai.agent.referrals import ReferralStore
from medai.agent.tools import Toolbox, ToolResult, describe, search_terms, tool_specs
from medai.agent.tracing import mark_failed, span

log = logging.getLogger(__name__)

MAX_MODEL_CALLS = 6  # per turn; stops a model that keeps calling tools
MAX_REVISIONS = 2
MAX_TOOL_CALLS_AT_ONCE = 4
HISTORY_SHOWN = 10  # messages of earlier conversation that the model sees


class State(TypedDict, total=False):
    # Input for one turn.
    message: str
    photo_id: str | None  # only when a new photo came with this message
    # Kept for the whole conversation.
    history: Annotated[list[dict[str, str]], operator.add]
    finding: dict | None
    spot_known: bool  # the person has mentioned or shown a spot of their own
    passages: dict[str, dict]
    reasons: list[str]  # why this person was told to see a clinician
    referral: dict | None  # status: offered, sent or declined
    # Working memory. `begin` clears it, so tool output never piles up across turns.
    reasons_before: list[str]  # as they were when the turn began
    scratch: list[AnyMessage]
    steps: list[dict]
    model_calls: int
    revisions: int
    photo_failed: bool
    model_referral: str | None
    offer: list[str]  # reasons for a referral to offer now; empty means no offer
    verdict: str  # accept, revise or replace
    reply: dict | None


class NoPendingReferral(Exception):
    pass


class Agent:
    def __init__(
        self,
        llm: BaseChatModel,
        toolbox: Toolbox,
        referrals: ReferralStore | None = None,
        *,
        checkpointer: Checkpointer = None,
        guardrails: bool = True,
        model_name: str = "unknown",
        timeout: float = 60,
        attempts: int = 2,
    ):
        self.llm = llm.bind_tools(tool_specs())
        self.toolbox = toolbox
        self.referrals = referrals or ReferralStore()
        self.guardrails = guardrails
        self.model_name = model_name
        self.timeout = timeout
        self.attempts = attempts
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._running: set[asyncio.Task] = set()

        graph = StateGraph(State)
        graph.add_node("begin", self._begin)
        graph.add_node("think", self._think)
        graph.add_node("act", self._act)
        graph.add_node("review", self._review)
        graph.add_node("respond", self._respond)
        graph.add_node("confirm", self._confirm)
        graph.add_edge(START, "begin")
        graph.add_edge("begin", "think")
        graph.add_conditional_edges("think", self._after_think, ["act", "review"])
        graph.add_edge("act", "think")
        graph.add_conditional_edges("review", self._after_review, ["think", "respond"])
        graph.add_conditional_edges("respond", self._after_respond, ["confirm", END])
        graph.add_edge("confirm", END)
        self.graph = graph.compile(checkpointer=checkpointer)

    # --- Public interface -----------------------------------------------------------------------

    async def turn(
        self, thread_id: str, message: str, photo_id: str | None = None
    ) -> AsyncIterator[dict]:
        """Run one turn and yield events: `step`, `reply` and possibly `referral_offer`.

        The turn runs in its own task. If the caller goes away, it still finishes and is saved.
        """
        events: asyncio.Queue[dict | None] = asyncio.Queue()
        inputs: State = {"message": message, "photo_id": photo_id}
        task = asyncio.create_task(self._run(thread_id, inputs, events.put_nowait))
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        while (event := await events.get()) is not None:
            yield event
        await task  # raises if the turn failed

    async def _run(self, thread_id: str, inputs: State, emit: Callable[[Any], None]) -> None:
        try:
            async with self._lock(thread_id):  # one turn at a time per conversation
                with span("invoke_agent", "medai", **{"conversation.id": thread_id}):
                    stream = self.graph.astream(
                        inputs, _config(thread_id), stream_mode=["custom", "updates"]
                    )
                    async for mode, chunk in cast(AsyncIterator[tuple[str, Any]], stream):
                        if mode == "custom":
                            emit(chunk)
                        elif "respond" in chunk:
                            emit({"type": "reply", **chunk["respond"]["reply"]})
                        elif "__interrupt__" in chunk:
                            emit({"type": "referral_offer", **chunk["__interrupt__"][0].value})
        finally:
            emit(None)

    async def decide(self, thread_id: str, approve: bool) -> dict:
        """Continue a conversation that is waiting for a yes or no on a referral."""
        async with self._lock(thread_id):
            waiting = await self.graph.aget_state(_config(thread_id))
            if waiting.next != ("confirm",):
                raise NoPendingReferral
            state = await self.graph.ainvoke(Command(resume=approve), _config(thread_id))
        return state["referral"]

    def _lock(self, thread_id: str) -> asyncio.Lock:
        lock = self._locks.get(thread_id)
        if lock is None:
            lock = self._locks[thread_id] = asyncio.Lock()
        return lock

    # --- Steps ----------------------------------------------------------------------------------

    async def _begin(self, state: State) -> dict:
        update: dict = {
            "reasons_before": state.get("reasons") or [],
            "scratch": [], "steps": [], "model_calls": 0, "revisions": 0, "photo_failed": False,
            "model_referral": None, "offer": [], "verdict": "", "reply": None,
        }  # fmt: skip
        if state.get("photo_id"):
            update["finding"] = None  # the result of an earlier photo no longer applies
        return update

    async def _think(self, state: State) -> dict:
        """One call to the language model. If it fails, `review` falls back to the notes."""
        history = [
            HumanMessage(m["text"]) if m["role"] == "user" else AIMessage(m["text"])
            for m in (state.get("history") or [])[-HISTORY_SHOWN:]
        ]
        messages = [
            SystemMessage(system_prompt(dict(state))),
            *history,
            HumanMessage(state["message"]),
            *state["scratch"],
        ]
        start = time.perf_counter()
        step: dict = {"kind": "model", "name": self.model_name, "ok": True}
        scratch = list(state["scratch"])
        with span("chat", self.model_name, **{"request.model": self.model_name}) as current:
            try:
                answer = _without_thinking(await self._call_model(messages))
                usage: Any = answer.usage_metadata or {}
                step["input_tokens"] = usage.get("input_tokens", 0)
                step["output_tokens"] = usage.get("output_tokens", 0)
                current.set_attribute("gen_ai.usage.input_tokens", step["input_tokens"])
                current.set_attribute("gen_ai.usage.output_tokens", step["output_tokens"])
                scratch.append(answer)
                called = [c["name"] for c in answer.tool_calls]
                step["detail"] = f"Chose {', '.join(called)}" if called else "Wrote a reply"
            except Exception as e:  # any provider error leads to the same safe fallback
                log.warning("Model call failed: %s", type(e).__name__)
                mark_failed(current, type(e).__name__)
                step |= {"ok": False, "detail": "The language model did not answer"}
        return {
            "scratch": scratch,
            "model_calls": state["model_calls"] + 1,
            "steps": self._log(state, step, start),
        }

    async def _call_model(self, messages: list[AnyMessage]) -> AIMessage:
        for attempt in range(1, self.attempts + 1):
            try:
                async with asyncio.timeout(self.timeout):
                    return await self.llm.ainvoke(messages)
            except Exception:
                if attempt == self.attempts:
                    raise
                await asyncio.sleep(0.5 * 2**attempt)
        raise AssertionError("unreachable")

    def _after_think(self, state: State) -> str:
        wants_tools = bool(_last_answer(state) and _last_answer(state).tool_calls)
        return "act" if wants_tools and state["model_calls"] < MAX_MODEL_CALLS else "review"

    async def _act(self, state: State) -> dict:
        """Run the tools the model asked for, one after the other, and hand back the results."""
        changed: dict = {}
        messages: list[AnyMessage] = []
        for i, call in enumerate(_last_answer(state).tool_calls):
            current = {**state, **changed}
            if i < MAX_TOOL_CALLS_AT_ONCE:
                result, steps = await self._use_tool(call["name"], call["args"], current)
                changed |= result.update | {"steps": steps}
                content = result.text
            else:  # providers require an answer to every call
                content = '{"error": "Too many tool calls at once. This one was skipped."}'
            messages.append(ToolMessage(content, tool_call_id=call["id"], name=call["name"]))
        return changed | {"scratch": [*state["scratch"], *messages]}

    async def _use_tool(
        self, name: str, args: dict, state: dict, by: str = "model"
    ) -> tuple[ToolResult, list[dict]]:
        start = time.perf_counter()
        with span("execute_tool", name, **{"tool.name": name}) as current:
            result = await self.toolbox.call(name, args, state)
            if not result.ok:
                mark_failed(current, result.summary)
        step = {
            "kind": "tool", "name": name, "by": by, "ok": result.ok,
            "query": args.get("query", ""), "detail": result.summary,
        }  # fmt: skip
        return result, self._log(state, step, start)

    async def _review(self, state: State) -> dict:
        """Apply the safety rules to the draft and decide whether it may be shown."""
        answer = _last_answer(state)
        draft = "" if answer is None or answer.tool_calls else answer.text
        if not self.guardrails:
            wanted = [state["model_referral"]] if state["model_referral"] else []
            return {
                "reasons": _merge(state.get("reasons"), wanted),
                "offer": wanted,
                "verdict": "accept" if draft.strip() else "replace",
            }

        changed: dict = {}
        problems = []
        if state.get("photo_id") and not state.get("finding") and not state["photo_failed"]:
            # The model overlooked the photo. The rules below need its result, so get it now.
            result, steps = await self._use_tool("classify_lesion", {}, dict(state), by="rules")
            changed |= result.update | {"steps": steps}
            problems.append(f"It ignores the photo. The result is: {result.text}")
        now: dict = {**state, **changed}

        finding = now.get("finding") if now.get("photo_id") else None
        known_spot = now.get("spot_known", False)
        about_own = policy.about_own_spot(now["message"], known_spot)
        found = policy.referral_reasons(now["message"], finding, now["photo_failed"], known_spot)
        if not found and now["model_referral"]:
            found = [f"The assistant suggested it: {now['model_referral']}"]
        # Compare with the start of the turn: a rejected draft brings us here more than once.
        known = state["reasons_before"]
        reasons = _merge(known, found)
        if now.get("photo_id") or any(r not in known for r in found):
            offer = found  # a second photo counts as new, even when the reason is the same
        elif (now.get("referral") or {}).get("status") == "offered":
            offer = reasons  # asked before and never answered
        else:
            offer = []

        problems += policy.reply_problems(
            draft,
            known_refs=[int(r) for r in now.get("passages") or {}],
            about_own_spot=about_own,
            needs_care=bool(reasons),
            photo=finding,
        )
        if not problems:
            verdict = "accept"
        elif (
            answer is not None
            and state["revisions"] < MAX_REVISIONS
            and state["model_calls"] < MAX_MODEL_CALLS
        ):
            verdict = "revise"
            fixes = "\n".join(f"- {p}" for p in problems)
            note = HumanMessage(CORRECTION.format(problems=fixes))
            changed["scratch"] = [*state["scratch"], note]
        else:
            verdict = "replace"
        step = {
            "kind": "check", "name": "safety rules", "ok": verdict == "accept",
            "detail": " ".join(problems) or "Passed",
        }  # fmt: skip
        return changed | {
            "reasons": reasons,
            "spot_known": known_spot or about_own or bool(now.get("photo_id")),
            "offer": offer,
            "revisions": state["revisions"] + (verdict == "revise"),
            "verdict": verdict,
            "steps": self._log(now, step),
        }

    def _after_review(self, state: State) -> str:
        return "think" if state["verdict"] == "revise" else "respond"

    async def _respond(self, state: State) -> dict:
        changed: dict = {}
        if state["verdict"] == "accept":
            text = _last_answer(state).text.strip()
        else:
            text, changed = await self._answer_from_notes(state)
        passages = changed.get("passages") or state.get("passages") or {}
        cited = [r for r in map(str, policy.cited_refs(text)) if r in passages]
        photo = state.get("finding") if state.get("photo_id") else None
        reply = {
            "text": text,
            "citations": [{"ref": int(r), **passages[r]} for r in cited],
            "photo": describe(photo) if photo else None,
            "written_by": "model" if state["verdict"] == "accept" else "fallback",
            "reasons": state["offer"],
        }
        said = [{"role": "user", "text": state["message"]}, {"role": "assistant", "text": text}]
        if state["offer"]:
            changed["referral"] = {"status": "offered"}
        return changed | {"reply": reply, "history": said}

    async def _answer_from_notes(self, state: State) -> tuple[str, dict]:
        """A reply without the model: the photo result and a quote from the best note."""
        photo = state.get("finding") if state.get("photo_id") else None
        query = search_terms(state["message"], photo)
        result, steps = await self._use_tool(
            "search_notes", {"query": query}, dict(state), by="rules"
        )
        notes = result.content.get("notes")
        parts = []
        if photo:
            parts.append(f"{describe(photo)['result']}. This is not a diagnosis.")
        elif state["photo_failed"]:
            parts.append("I could not analyse the photo.")
        if notes:
            quote = " ".join(re.split(r"(?<=[.!?])\s+", notes[0]["text"])[:3])
            parts.append(f"This is what my notes say: {quote} [{notes[0]['ref']}]")
        elif not parts:
            parts.append(
                "I can only help with questions about skin, and my notes do not cover this."
            )
        return " ".join(parts), result.update | {"steps": steps}

    def _after_respond(self, state: State) -> str:
        return "confirm" if state["offer"] else END

    async def _confirm(self, state: State, config: RunnableConfig) -> dict:
        """Pause until the person decides. Nothing before `interrupt` may have a side effect,
        because this step runs again from the top when the conversation continues."""
        finding = state.get("finding")
        content = {
            "reasons": state["offer"],
            "photo": describe(finding) if finding else None,
            "message": state["message"],
        }
        approved = interrupt(content)
        if approved is not True:
            return {"referral": {"status": "declined"}}
        key = f"{config['configurable']['thread_id']}:{len(state['history'])}"
        return {"referral": {"status": "sent", "number": self.referrals.add(key, content)}}

    # --- Helpers --------------------------------------------------------------------------------

    @staticmethod
    def _log(state: Any, step: dict, start: float | None = None) -> list[dict]:
        """Add a step to the record of this turn and show it to whoever is watching."""
        step = step | {"ms": round((time.perf_counter() - start) * 1000) if start else 0}
        get_stream_writer()({"type": "step", **step})
        return [*state["steps"], step]


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}


def _last_answer(state: State) -> Any:
    """The newest model message of this turn, or None if the last call failed."""
    last = state["scratch"][-1] if state["scratch"] else None
    return last if isinstance(last, AIMessage) else None


def _without_thinking(answer: AIMessage) -> AIMessage:
    """Some local models put their reasoning in the reply itself, between <think> tags."""
    if not isinstance(answer.content, str) or "<think>" not in answer.content:
        return answer
    visible = re.sub(r"<think>.*?(?:</think>|$)", "", answer.content, flags=re.S).strip()
    return answer.model_copy(update={"content": visible})


def _merge(old: list[str] | None, new: list[str]) -> list[str]:
    return list(dict.fromkeys([*(old or []), *new]))
