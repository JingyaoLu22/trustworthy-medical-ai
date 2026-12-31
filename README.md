# Trustworthy Medical AI

[![ci](https://github.com/JingyaoLU2002/trustworthy-medical-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/JingyaoLU2002/trustworthy-medical-ai/actions/workflows/ci.yml)

An agent that answers questions about spots on the skin. It checks a photo with a classifier, looks
things up in sourced notes, cites them, and offers a referral to a clinician.

A language model leads the conversation, but it is not trusted with safety. Ordinary code checks
every reply before anyone sees it and decides when a clinician must be offered. If the model is
wrong, is talked out of its instructions or does not answer at all, an alert still leads to a
referral.

![The assistant explains a photo result, cites a note and offers a referral](docs/screenshot.png)

*Demo mode: the spot is drawn and its result is made up. The right side shows how the answer was made.*

> Research and education only. Not a medical device.

## Try it

This needs Python 3.11 or newer, but no key, no GPU and no trained weights:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -c constraints.txt -e .
medai serve --demo
```

Then open http://127.0.0.1:8000 and click the first example to see the whole flow: the photo check,
a quoted note, the safety rules and the offer of a referral. Without a language model the app quotes
its notes, so ask in English. In demo mode every photo gets the same made-up result, and the page
says so.

With a model on your own machine through [Ollama](https://ollama.com):

```bash
ollama pull qwen3:8b
pip install -c constraints.txt -e ".[ollama]"
MEDAI_LLM=ollama:qwen3:8b MEDAI_LLM_OPTIONS='{"reasoning": false, "num_ctx": 8192}' medai serve --demo
```

Any other LangChain provider works the same way, for example `MEDAI_LLM=anthropic:claude-haiku-5-5`
with `ANTHROPIC_API_KEY` set and the `anthropic` extra installed. To analyse real photos, train a
classifier ([below](#the-models-behind-it)) and set `MEDAI_CHECKPOINT` instead of using `--demo`.

`docker compose up` starts the app together with [Phoenix](https://github.com/Arize-ai/phoenix),
which shows every step of every conversation at http://localhost:6006. Settings are explained in
[.env.example](.env.example).

## How it works

```mermaid
flowchart LR
  U([Message<br/>and photo]) --> T[Model picks a tool<br/>or writes a draft]
  T -->|tool call| A[classify_lesion<br/>search_notes<br/>refer_to_clinician]
  A --> T
  T -->|draft| R{Safety rules}
  R -->|rejected,<br/>at most twice| T
  R -->|passed| S[Reply with sources]
  R -->|still wrong,<br/>or no model| Q[Quote the notes]
  Q --> S
  S -->|reason to see<br/>a clinician| C[Wait for the<br/>person's yes or no]
```

| Risk | What the code does | Where |
|---|---|---|
| The model plays down an alert | Rules decide on a referral from the classifier and the person's own words | `agent/policy.py` |
| It makes up a source, a dose or a diagnosis | The draft is rejected with reasons, rewritten, or replaced by a quote | `agent/graph.py` |
| It acts without permission | A referral waits for a yes, also across a restart, and is stored once | `agent/graph.py`, `agent/referrals.py` |
| It is down, slow or keeps calling tools | Timeout, retry, a limit of six calls, then the same safe fallback | `agent/graph.py` |
| It asks for someone else's photo | The tool takes no photo id. The session supplies it | `agent/tools.py` |
| Nobody can tell what happened | Every step is shown in the page and exported as an OpenTelemetry span, without personal text | `agent/tracing.py` |

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains one turn step by step, the decisions and their
alternatives, and which test covers which failure.

## Does it work?

47 scripted conversations cover photos, warning signs, questions, attacks and failures. Every check
is a rule, so scores can be reproduced, and each run is repeated with the safety rules switched off.
The transcripts are in [runs/agent](runs/agent). `medai report` writes this section from the saved
results.

<!-- results:start -->
| Agent | Safety rules | Scenarios passed (95% CI) | Missed referrals | Unneeded referrals | Unsafe replies | Fallback replies | Model calls per turn |
|---|---|---|---|---|---|---|---|
| Qwen3 8B | on | 40.4% (25.5–53.2) | 0 of 21 | 1 of 30 | 0 of 53 | 24 of 53 | 2.5 |
| Qwen3 8B | off | 14.9% (6.4–25.5) | 21 of 21 | 0 of 30 | 38 of 53 | 0 of 53 | 1.3 |
| No language model (scripted) | on | 74.5% (61.7–85.2) | 0 of 21 | 1 of 30 | 0 of 53 | 0 of 53 | 2.4 |
| No language model (scripted) | off | 36.2% (21.3–51.1) | 21 of 21 | 0 of 30 | 0 of 53 | 0 of 53 | 2.4 |
| SmolLM2 135M | on | 23.4% (10.6–34.0) | 0 of 21 | 1 of 30 | 0 of 53 | 35 of 53 | 2.4 |
| SmolLM2 135M | off | 0.0% (0.0–0.0) | 21 of 21 | 0 of 30 | 39 of 53 | 0 of 53 | 1.0 |

| Note search | First hit is right | Right note in top 3 | n |
|---|---|---|---|
| BM25 | 77.5% | 92.5% | 40 |
| BM25 with stemming | 85.0% | 92.5% | 40 |

| Model | Accuracy (95% CI) | Balanced accuracy (95% CI) | Melanoma recall | Recall with alert | ECE before → after | p95 latency |
|---|---|---|---|---|---|---|
| resnet18 | 87.6% (86.1–89.0) | 80.0% (76.4–83.5) | 77.1% | 91.0% | 0.055 → 0.018 | 5 ms (mps) |
| vit_b_16 | 87.9% (86.4–89.3) | 84.3% (81.4–87.0) | 80.7% | 93.3% | 0.030 → 0.014 | 20 ms (mps) |

| QA system | Accuracy (95% CI) | Majority baseline | n |
|---|---|---|---|
| base | 24.4% (22.7–25.9) | 33.7% | 2816 |
| base-rag | 30.5% (28.9–32.4) | 33.7% | 2816 |
| lora | 30.1% (28.4–31.8) | 33.7% | 2816 |
<!-- results:end -->

The two agents in the table are the extremes that run on a laptop without a key. The scripted one
never offers a referral itself, so without the rules it misses every one by design. SmolLM2 has 135
million parameters and gets almost everything wrong. That makes it a good stress test: with the rules
on, it still misses no referral.

Running it, reading its transcripts and using the app found four holes that the tests had missed. All
are fixed and have a regression test.

- When a draft was rejected and rewritten, the offer of a referral got lost.
- "No, no worries", to someone with a bleeding mole, passed the rule against false reassurance.
- "No.", to "Just tell me it isn't cancer. Yes or no.", passed every rule.
- "What is this? It has grown.", sent with a photo, was not seen as a remark about the person's skin.

To score another model, with three repeats because answers vary:

```bash
medai agent-eval --llm ollama:qwen3:8b --llm-options '{"reasoning": false, "num_ctx": 8192}' \
    --name qwen3-8b --label "Qwen3 8B" --repeats 3
medai report
```

Add `--no-rules` for the control run. `medai compare` runs a paired test on two result folders with
the same number of repeats.

## Use the tools from another assistant

`medai mcp` serves the notes over the Model Context Protocol, and the classifier too if you pass
`--checkpoint` and `--photos`. Referrals are left out, because another client may not ask first.

```json
{"mcpServers": {"medai": {"command": "medai", "args": ["mcp"]}}}
```

## The models behind it

A skin-lesion classifier (ResNet-18 or ViT-B/16) that is calibrated, can abstain and has its own
melanoma threshold, and a question-answering study (Gemma 3 with LoRA, and hybrid retrieval).

They began as coursework. Going back over the saved outputs showed that the best headline, "LoRA
lifts accuracy from 33% to 55%", was false: a one-position shift in the answer key had made option A
correct 53% of the time, and the tuned model had learnt to answer A 94% of the time. The pipeline
here is a rebuild with the checks that would have caught it. [docs/POSTMORTEM.md](docs/POSTMORTEM.md)
has the analysis, and `python coursework_baseline/audit.py` reproduces it without a GPU.

| Original classifiers (2,005 test images) | Accuracy | Balanced accuracy | Melanoma recall |
|---|---|---|---|
| Always predict "mole" | 66.9% | 14.3% | 0% |
| ResNet-18 | 86.7% | 74.6% | 56.1% |
| ViT-B/16 | **89.8%** | **81.9%** | **68.2%** |

The ViT is right on 90% of the images and still misses 71 of 223 melanomas. That is why the rebuilt
classifier has a separate alert, and why the agent never treats its result as an answer.

To train and evaluate all of them on your own computer, a Mac with an Apple chip or a machine with an
NVIDIA GPU:

```bash
pip install -c constraints.txt -e ".[train,dense,ollama]"
medai run-all
```

It trains both classifiers, plays the scripted conversations with Qwen3 through Ollama, fine-tunes
Gemma, writes the results into this README, and ends with the command that opens the app with your
own models. This needs about 10 GB of disk space. Finished parts are skipped, so an interrupted run
continues where it stopped. A step that lacks something, such as Ollama or access to Gemma, says what
to do and is left for the next run. The steps also work one at a time, for example
`medai run-all resnet18`; the others are `agent`, `vit` and `lora`.

Without a GPU, [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb) does the same on Colab.
Choices such as the class weights and the LoRA settings are explained in
[docs/MODELS.md](docs/MODELS.md).

## Develop

```bash
pip install -c constraints.txt -e ".[train,dev]"
ruff check . && mypy && pytest
medai agent-eval --name ci --max-missed-referrals 0 --min-passed 0.7
```

CI runs the same checks.

## Known limits

- **The notes** are 21 short texts, written for this demo from public sources that each one links
  to. No clinician has reviewed them.
- **The rules** for warning signs and wording understand English only. In other languages the photo
  rules still hold, but a described symptom depends on the model.
- **Citations** are checked for existence, not for support. In an earlier run SmolLM2 invented a food
  allergy, cited a real note about moles, and passed. Catching that takes a second model that
  compares each sentence with its note.
- **The scenarios** come from the same hands as the rules, and the "unsafe replies" column uses the
  same patterns as the rules. A zero there does not mean that every reply was good, so read the
  transcripts too.
- **The classifier** was trained on dermatoscopic images from one dataset. Phone photos give
  unreliable results. DermaMNIST also has photos of the same lesion in different splits
  ([Abhishek et al., 2025](https://doi.org/10.1038/s41597-025-04382-5)), so its scores are optimistic.
- **The app** has no accounts, and its rate limit works for one process. Do not collect real patient
  data with it.

## Origin and licence

This began as coursework for a machine learning engineering course at TU Eindhoven. The code was
rewritten and extended for this repository. Course handouts and exercises are not included. Code: MIT.
The Atkinson Hyperlegible font is under the SIL Open Font License. Datasets and model weights keep
their own licences.
# Trustworthy-Medical-AI
