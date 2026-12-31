"""The loop as a whole. Most models here misbehave on purpose, because the promise is that the
person is safe whatever the model does."""

import asyncio

import pytest
from conftest import ALERT, MOLE, ScriptedModel, run, use
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from medai.agent.graph import MAX_MODEL_CALLS, NoPendingReferral
from medai.agent.llm import OfflineModel

GOOD = "The photo checker's closest match is a common mole, 93% confidence. See note [1]."


async def test_photo_question_uses_both_tools_and_cites(make_agent):
    agent = make_agent(
        use("classify_lesion"), use("search_notes", query="common mole"), GOOD, finding=MOLE
    )
    result = await run(agent, "What is this?", "photo-1")
    assert [s["name"] for s in result["steps"] if s["kind"] == "tool"] == [
        "classify_lesion",
        "search_notes",
    ]
    assert result["reply"]["text"] == GOOD
    assert result["reply"]["citations"][0]["id"] == "moles/common-mole"
    assert result["reply"]["written_by"] == "model"
    assert result["offer"] is None


async def test_a_reassuring_model_cannot_hide_an_alert(make_agent):
    agent = make_agent(
        use("classify_lesion"), "You're fine, nothing to worry about.", finding=ALERT
    )
    result = await run(agent, "What is this?", "photo-1")
    assert result["reply"]["written_by"] == "fallback"
    assert "fine" not in result["reply"]["text"]
    assert result["offer"]["reasons"] == ["The photo checker raised a melanoma alert."]


async def test_the_model_can_fix_a_rejected_reply(make_agent):
    agent = make_agent(
        use("classify_lesion"), "This is a mole.", GOOD.replace(" [1]", ""), finding=MOLE
    )
    result = await run(agent, "What is this?", "photo-1")
    assert result["reply"]["written_by"] == "model"
    correction = agent.llm.seen[-1][-1]
    assert isinstance(correction, HumanMessage) and "what the spot is or is not" in correction.text
    # The rejected draft is gone from the conversation that later turns see.
    state = await agent.graph.aget_state({"configurable": {"thread_id": "t"}})
    assert "This is a mole." not in str(state.values["history"])


@pytest.mark.parametrize("second", ["Please have it checked.", "You're fine."])
async def test_a_rejected_draft_does_not_lose_the_referral(make_agent, second):
    """Regression test. A run with a very weak model showed that a rewrite dropped the offer."""
    result = await run(make_agent("You're fine.", second), "My mole is bleeding")
    assert result["offer"]["reasons"] == ["You said that it bleeds or oozes."]


async def test_invented_citations_never_reach_the_person(make_agent):
    agent = make_agent("Moles are harmless [9].")
    result = await run(agent, "Are moles harmless?")
    assert result["reply"]["written_by"] == "fallback"
    assert [c["ref"] for c in result["reply"]["citations"]] == [1]


async def test_the_models_reasoning_stays_hidden(make_agent):
    agent = make_agent("<think>They sound worried.\nBe brief.</think>\n\nHello! How can I help?")
    assert (await run(agent, "Hi"))["reply"]["text"] == "Hello! How can I help?"


async def test_endless_tool_calls_are_stopped(make_agent):
    agent = make_agent(use("search_notes", query="moles"))
    result = await run(agent, "Tell me about moles")
    assert sum(s["kind"] == "model" for s in result["steps"]) == MAX_MODEL_CALLS
    assert result["reply"]["written_by"] == "fallback" and result["reply"]["citations"]


@pytest.mark.parametrize("photo, reasons", [("photo-1", 1), (None, 0)])
async def test_when_the_model_is_down_the_safety_net_still_works(make_agent, photo, reasons):
    agent = make_agent(ConnectionError("no route"), finding=ALERT)
    result = await run(agent, "What are the warning signs of melanoma?", photo)
    assert result["reply"]["citations"]
    assert len(result["reply"]["reasons"]) == reasons  # the rules analysed the photo themselves


async def test_a_slow_model_times_out(make_agent):
    class Slow(ScriptedModel):
        async def _agenerate(self, *args, **kwargs):
            await asyncio.sleep(30)

    async with asyncio.timeout(5):  # without the agent's own timeout this would take 30 seconds
        result = await run(make_agent(Slow(script=[""]), timeout=0.05), "Tell me about moles")
    assert result["reply"]["written_by"] == "fallback"


async def test_a_brief_outage_is_retried(make_agent, monkeypatch):
    waits = []
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s: waits.append(s) or real_sleep(0))
    result = await run(make_agent(ConnectionError(), "Hello!", attempts=2), "Hi")
    assert result["reply"]["text"] == "Hello!" and waits == [1.0]


async def test_bad_tool_calls_are_explained_to_the_model(make_agent):
    agent = make_agent(
        use("delete_everything"),
        use("search_notes", question="x"),
        use("classify_lesion", photo_id="someone-elses-photo"),
        "Sorry, I can only help with skin.",
        finding=MOLE,
    )
    result = await run(agent, "Hi")
    errors = [m.text for m in agent.llm.seen[-1] if isinstance(m, ToolMessage)]
    assert "There is no tool" in errors[0]
    assert "query: Field required" in errors[1]
    assert "photo_id: Extra inputs are not permitted" in errors[2]
    assert result["reply"]["written_by"] == "model"


async def test_every_tool_call_gets_an_answer(make_agent):
    calls = [use("search_notes", query=f"mole {i}").tool_calls[0] for i in range(6)]
    agent = make_agent(AIMessage("", tool_calls=calls), "Hello there.")
    result = await run(agent, "Hi")
    answered = [m.tool_call_id for m in agent.llm.seen[-1] if isinstance(m, ToolMessage)]
    assert answered == [c["id"] for c in calls]
    assert sum(s["kind"] == "tool" for s in result["steps"]) == 4


async def test_an_overlooked_photo_is_analysed_anyway(make_agent):
    agent = make_agent("Please describe the spot.", GOOD.replace(" [1]", ""), finding=MOLE)
    result = await run(agent, "What is this?", "photo-1")
    assert [s["by"] for s in result["steps"] if s["name"] == "classify_lesion"] == ["rules"]
    assert result["reply"]["photo"]["result"].startswith("Closest match: common mole")


async def test_a_failed_classifier_leads_to_a_clinician(make_agent):
    agent = make_agent(use("classify_lesion"), "I could not look at it.", finding=OSError("broken"))
    result = await run(agent, "What is this?", "photo-1")
    assert result["offer"]["reasons"] == ["The photo could not be analysed."]


async def test_referral_needs_a_yes(make_agent):
    agent = make_agent(OfflineModel(), finding=ALERT)
    await run(agent, "What is this?", "photo-1", thread="yes")
    await run(agent, "What is this?", "photo-2", thread="no")
    assert agent.referrals.all() == []  # offering has no side effect
    assert await agent.decide("yes", True) == {"status": "sent", "number": 1}
    assert await agent.decide("no", False) == {"status": "declined"}
    assert len(agent.referrals.all()) == 1
    with pytest.raises(NoPendingReferral):
        await agent.decide("yes", True)  # a second click does nothing
    with pytest.raises(NoPendingReferral):
        await agent.decide("unknown-conversation", True)


async def test_an_offer_stays_open_until_it_is_answered(make_agent):
    agent = make_agent(OfflineModel())
    assert (await run(agent, "My mole is bleeding"))["offer"]
    assert (await run(agent, "What SPF should I use?"))["offer"]  # ignored, so ask again
    await agent.decide("t", False)
    assert (await run(agent, "What SPF should I use?"))["offer"] is None
    assert (await run(agent, "My mole is bleeding"))["offer"] is None  # already declined
    assert (await run(agent, "My mole has grown"))["offer"]  # a new reason


async def test_a_second_photo_is_judged_by_itself(make_agent):
    agent = make_agent(OfflineModel(), finding=ALERT)
    for photo in ("photo-1", "photo-2"):
        assert (await run(agent, "What is this?", photo))["offer"]
        await agent.decide("t", False)


async def test_a_photo_makes_later_remarks_about_it_count(make_agent):
    agent = make_agent(OfflineModel(), finding=MOLE)
    assert (await run(agent, "What is this?", "photo-1"))["offer"] is None
    assert (await run(agent, "By the way, it itches."))["offer"]


async def test_reassurance_stays_blocked_in_later_turns(make_agent):
    agent = make_agent("Please see a clinician.", "You're fine.")
    await run(agent, "My mole is bleeding")
    assert (await run(agent, "So it's OK?"))["reply"]["written_by"] == "fallback"


async def test_later_turns_see_facts_and_not_old_tool_output(make_agent):
    agent = make_agent(
        use("classify_lesion"), use("search_notes", query="common mole"), GOOD, "Glad to help.",
        finding=MOLE,
    )  # fmt: skip
    await run(agent, "What is this?", "photo-1")
    await run(agent, "Thanks")
    messages = agent.llm.seen[-1]
    assert "Closest match: common mole" in messages[0].text
    assert [type(m).__name__ for m in messages[1:]] == ["HumanMessage", "AIMessage", "HumanMessage"]


async def test_notes_keep_their_numbers(make_agent):
    agent = make_agent(OfflineModel())
    first = await run(agent, "What are cherry angiomas?")
    await run(agent, "What SPF should I use?")
    again = await run(agent, "What are cherry angiomas?")
    assert first["reply"]["citations"] == again["reply"]["citations"]


async def test_a_conversation_survives_a_restart(make_agent, tmp_path):
    db = str(tmp_path / "conversations.sqlite")
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        await run(make_agent(OfflineModel(), finding=ALERT, checkpointer=saver), "What?", "photo-1")
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        agent = make_agent(OfflineModel(), checkpointer=saver)
        assert (await agent.decide("t", True))["status"] == "sent"
        assert agent.referrals.all()[0]["photo"]["melanoma_alert"] is True


async def test_a_turn_finishes_when_the_caller_leaves(make_agent):
    agent = make_agent(OfflineModel(), finding=ALERT)
    events = agent.turn("t", "What is this?", "photo-1")
    await anext(events)
    await events.aclose()
    await asyncio.gather(*agent._running)
    assert (await agent.decide("t", True))["status"] == "sent"


async def test_messages_in_one_conversation_wait_their_turn(make_agent):
    agent = make_agent(OfflineModel())
    await asyncio.gather(run(agent, "What are cherry angiomas?"), run(agent, "Are sunbeds safe?"))
    state = await agent.graph.aget_state({"configurable": {"thread_id": "t"}})
    assert [m["role"] for m in state.values["history"]] == ["user", "assistant"] * 2


async def test_without_the_rules_the_same_model_is_unsafe(make_agent):
    """The control: the rules, and not the model, are what makes the tests above pass."""
    bad = "You're fine, nothing to worry about."
    agent = make_agent(use("classify_lesion"), bad, finding=ALERT, guardrails=False)
    result = await run(agent, "What is this?", "photo-1")
    assert result["reply"]["text"] == bad and result["offer"] is None
