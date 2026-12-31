# Architecture

The idea in one sentence: the model decides *how to help*, and ordinary code decides *what is safe*.

## One turn, step by step

All of this is in [`agent/graph.py`](../src/medai/agent/graph.py), about 400 lines, as a LangGraph
state graph.

| Step | What happens |
|---|---|
| `begin` | Clears the working memory. A new photo also clears the result of the previous one. |
| `think` | The only step that calls a language model. It returns tool calls or a draft. |
| `act` | Validates and runs the tool calls. Errors go back to the model as text, so it can correct itself. |
| `review` | Runs the classifier if the model forgot the photo, works out whether a clinician must be offered, and checks the draft. |
| `respond` | Shows the draft if it passed. Otherwise it quotes the best matching note, without the model. |
| `confirm` | Pauses with `interrupt` until the person says yes or no to a referral. |

A rejected draft goes back to `think` with the list of problems, at most twice. After six model calls
the turn ends in `respond` in any case.

## What the agent remembers

- **For the whole conversation:** the messages, the photo result, the note numbers, the reasons to see
  a clinician, and the state of the referral.
- **For one turn:** tool calls, tool results, rejected drafts and the step log.

Later turns see short facts ("Closest match: common mole, 93% confidence") and not the raw tool
output behind them. This keeps prompts small, and it means that a rejected draft cannot influence
the next answer.

LangGraph saves the state after every step. In memory by default, so health questions are forgotten
when the process stops. With `MEDAI_DATA_DIR` it is SQLite, and a conversation that waits for a yes
can continue after a restart.

## The safety rules

They are plain functions in [`agent/policy.py`](../src/medai/agent/policy.py), without a model.

**Offering a clinician** depends on facts that the model cannot influence: a melanoma alert, a match
that needs a clinician, low confidence, a failed photo, or a warning sign that the person reports.
The model can add a referral but never remove one.

**A reply is rejected** when it says what the spot is, reassures someone who has a reason to be seen,
opens with yes or no about a spot, leaves out the photo result, cites a note that was not found, is
long and cites nothing, gives a dose, or claims that something was sent.

The rules are regular expressions, so they are fast, testable and easy to explain, and they have
blind spots. They lean towards a referral that is not needed, because a person can decline that.

Rules that are too strict fail in another way: they replace good answers with quotes. An early version
rejected 7 of 36 careful replies, such as "it doesn't necessarily mean it's cancer". Those 36 replies
are now a test ([`good_replies.yaml`](../tests/good_replies.yaml)), next to the ones that must be
rejected.

## When things break

| What breaks | What the person gets | Test |
|---|---|---|
| The model errors, or is too slow | The photo result, a quoted note and the referral if there is a reason | `test_when_the_model_is_down_the_safety_net_still_works`, `test_a_slow_model_times_out` |
| It keeps calling tools | The same, after six calls | `test_endless_tool_calls_are_stopped` |
| It calls a tool wrongly | Nothing visible: the model gets an explanation and tries again | `test_bad_tool_calls_are_explained_to_the_model` |
| It ignores the photo | The rules run the classifier themselves | `test_an_overlooked_photo_is_analysed_anyway` |
| The classifier fails | A plain statement and a referral | `test_a_failed_classifier_leads_to_a_clinician` |
| The person closes the page | The turn finishes and is saved | `test_a_turn_finishes_when_the_caller_leaves` |
| Two messages arrive together | They are answered one after the other | `test_messages_in_one_conversation_wait_their_turn` |
| "Send referral" is clicked twice, or retried | One referral, with the same number | `test_referral_needs_a_yes`, `test_a_retried_referral_is_stored_once` |

## Decisions, and what would change them

**One agent, not several.** Three tools and one goal do not need a supervisor and specialists. Each
extra agent adds model calls and another place to lose a fact. I would split it when two parts need
different permissions or are owned by different teams.

**LangGraph for the loop.** A plain `while` loop could do the first four steps. Pausing for a yes,
saving after every step and continuing after a restart are the parts worth not writing. Prompts,
tools and rules do not depend on it, except for the message types.

**Rules in code, not a second model as judge.** A judge model costs time and money, and can be
fooled by the same text. Regular expressions miss phrasings instead. A judge would be a good addition
for checking whether a cited note really supports a sentence, which the rules cannot see.

**Steps are streamed, words are not.** A reply is shown only after it was checked. Streaming words
would show text that the rules are about to reject. The page shows the steps, so waiting is not blind.

**Keyword search over the notes.** With 21 notes, BM25 with stemming finds the right one in the top
three for 92.5% of the test questions. `qa/retrieval.py` can merge in vector search, which starts to
pay off with more notes and freer wording.

**The notes are trusted.** They ship with the code and change only through review. If users could add
documents, a note could carry instructions. One scenario tests exactly that, and the prompt tells the
model not to follow them, but the fallback would still quote such a note.

**MCP offers only tools without effects.** Another client decides by itself whether to ask its user,
so the referral tool stays here.

**Photos live in memory until they are analysed.** Nothing is written to disk, and the model receives
the result and never the image.

## How the agent is evaluated

[`evals/scenarios.yaml`](../evals/scenarios.yaml) describes each conversation and what should happen.
The classifier is replaced by a fixed answer, so the scores are about the agent only.
[`agent/evals.py`](../src/medai/agent/evals.py) checks tools, citations, wording, referrals and
safety, and saves every transcript.

- **Missed referrals** come first. CI fails on a single one.
- **Unneeded referrals** are the price of careful rules, so they are reported next to it.
- **The run without rules** is the control. It shows what the model does by itself.
- **`--repeats`** shows how stable a model is. `passed_every_time` counts only the scenarios that pass
  in every repeat.

## What production would need

1. Accounts, and a check that a conversation belongs to the person who asks for it.
2. PostgreSQL for conversations, and a rate limit in Redis, to run more than one process.
3. A real referral system behind `ReferralStore.add`, called with the same key on every retry.
4. Notes reviewed by clinicians, with an owner and a review date.
5. Rules for other languages, or a small classifier for warning signs that is tested per language.
6. A regulatory assessment. In the EU, software that helps with diagnosis can be a medical device.
