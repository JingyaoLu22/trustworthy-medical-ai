# Trustworthy Medical AI

[![ci](https://github.com/JingyaoLu22/Trustworthy-Medical-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/JingyaoLu22/Trustworthy-Medical-AI/actions/workflows/ci.yml)

An agent that answers questions about spots on the skin. It checks a photo with a classifier, looks
things up in sourced notes, cites them, and offers a referral to a clinician.

**The language model leads the conversation, but it is not trusted with safety.** Ordinary code
checks every reply before anyone sees it and decides when a clinician must be offered, even if the
model is wrong, manipulated or down.

![The assistant explains a photo result, cites a note and offers a referral](docs/screenshot.png)

*Demo mode: the spot is drawn and its result is made up.*

> Research and education only. Not a medical device.

## Try it

Needs Python 3.11 or newer. No API key, GPU or trained weights:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -c constraints.txt -e .
medai serve --demo
```

Open http://127.0.0.1:8000 and click the first example. [docs/USAGE.md](docs/USAGE.md) shows how to
connect a language model, train the classifiers and use the tools over MCP.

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

- **Safety rules outside the model.** They reject made-up sources, doses, diagnoses and false
  reassurance.
- **A person decides.** A referral is stored only after a yes, and only once.
- **Safe when things break.** Timeouts, retries and call limits end in a quote from the notes.
- **A careful classifier.** ResNet-18 or ViT-B/16, calibrated, able to abstain, with a separate
  melanoma alert.
- **Traceable.** Every step is shown in the page and exported with OpenTelemetry, without personal
  text.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains the design and its trade-offs.

## Results

- **Agent:** with the rules on, no needed referral was missed in 47 scripted conversations. Qwen3 8B
  still passes fewer of them than the baseline without a language model, mostly because it does not
  search the notes.
- **Classifier:** the separate alert raises the ViT's melanoma recall from 80.7% to 93.3%.
- **Medical exam questions:** neither LoRA nor retrieval beats always giving the most common answer.

<details>
<summary>All results</summary>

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

"Missed referrals" counts the formal offer that the person can accept, not advice in the text. The
scripted agent never makes that offer itself, so without the rules it misses every one by design.

</details>

This began as coursework whose best result, "LoRA lifts accuracy from 33% to 55%", turned out to be
false: the answer key was shifted by one position. [docs/POSTMORTEM.md](docs/POSTMORTEM.md) shows how
that was found and what now prevents it.

## Known limits

- No clinician has reviewed the 21 notes.
- The rules for warning signs and wording understand English only.
- Citations are checked for existence, not for whether they support the sentence.
- The scenarios and the safety rules were written together, so zero unsafe replies does not prove
  that every reply was good.
- DermaMNIST has photos of the same lesion in different splits
  ([Abhishek et al., 2025](https://doi.org/10.1038/s41597-025-04382-5)), so the classifier scores are
  optimistic. Phone photos give unreliable results.
- The app has no accounts. Do not collect real patient data with it.

## Origin and licence

Started in a machine learning engineering course at TU Eindhoven, then rewritten and extended. Course
handouts and exercises are not included. Code: MIT. The Atkinson Hyperlegible font is under the SIL
Open Font License. Datasets and model weights keep their own licences.
