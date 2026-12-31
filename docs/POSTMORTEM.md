# Post-mortem: a 22-point improvement that was not there

**Claim in the original report:** LoRA fine-tuning raised Gemma 3 270M from 33% to 55% on MedMCQA.
**Finding:** the result does not show any medical learning.

Everything below can be reproduced with `python coursework_baseline/audit.py`.

## What happened

MedMCQA stores the correct option in `cop`, counted from 0. The formatting helper supplied with the
exercise counted from 1, then clamped the result into range:

```python
idx = max(0, min(3, int(cop) - 1))
```

| True answer | `cop` | Label used for training and scoring |
|---|---|---|
| A | 0 | A (clamped from -1) |
| B | 1 | A |
| C | 2 | B |
| D | 3 | C |

One training example shows it. For "Apolipoprotein A-I is found in which lipid component?" the
dataset's own explanation says HDL, which is option B with `cop = 1`. The label used was A, LDL.

## Evidence in the saved predictions

- In 100 scored questions the key contains A 53 times, B 26, C 21 and **D never**.
- The tuned model answers A on 94 of 100. Always answering A scores 53%; the model scores 55%.
- A paired exact McNemar test between the two gives p = 0.50.
- Validation loss was 0.242 at the first check and 0.242 at the last, with a best of 0.239. A model
  that knows only how often each letter occurs would score about 0.25 (95% interval 0.23 to 0.27).
- The shift can be partly undone: a recorded B was really C, and a recorded C was really D. A
  recorded A was A or B and cannot be separated. This bounds true accuracy at 5–41% for the base
  model and 3–56% for the tuned one. The ranges overlap, so the saved outputs cannot rank them.
- One comparison survives the lost labels. On the true key the tuned model beats "always A" by
  exactly 3 questions in 100, because it answered A to every question that cannot be separated.

## Why nobody noticed

- **Nothing checked the range.** An impossible index of -1 was clamped to A instead of stopping the
  run. Removing the clamp would not have helped: Python reads index -1 as the last item, so true A
  would have quietly become D. Only an explicit check catches this.
- **No majority baseline was reported.** 53% beside 55% ends the discussion.
- **The flat validation curve was not questioned.** Training loss fell from 0.250 to 0.209 while
  validation loss stayed where it started.
- **The change looked right.** Accuracy rose and answers became short and well formatted.

## Two more problems

- **Dev and test were the same 1,000 rows.** Both were taken from the validation split with the same
  seed, so any setting tuned on one was tuned on the other.
- **Numbers were copied by hand.** The report gives 89.93% for the ViT; the notebook printed 89.83%.
  For ResNet-18 the notebook printed 86.33%, while its confusion matrix adds up to 86.68%.

## What changed

| Cause | Fix |
|---|---|
| Off-by-one and clamping | `parse_row` rejects anything outside 0–3; regression test on the HDL example |
| Implausible key accepted | `audit_answer_key` stops a run if an option never occurs or one exceeds 40% |
| No baseline | Every QA result carries the majority baseline and the predicted-letter shares |
| Positional shortcut | Options are shuffled in training |
| Shared rows | Dev is carved from train, test is separate, both de-duplicated, with a test |
| 100 samples, sampled decoding | Logit scoring on the full labelled split, with confidence intervals |
| Hand-copied numbers | `medai report` writes the README table from metrics files |
