# The models: design notes

## Vision

**One loop for both models.** Only the config differs, so a difference in score is not a difference
in training code.

**Choosing a checkpoint.** Moles are 67% of the test set. Validation accuracy can rise while
melanoma recall falls, so checkpoints are chosen by balanced accuracy.

**Class weights.** Square-root inverse frequency. Full inverse weighting would give
dermatofibroma, about 1% of the data, enough pull to destabilise training.

**Freezing.** The new head trains alone first, so its random gradients do not damage the pretrained
features. A frozen backbone is also put in eval mode, because `requires_grad=False` does not stop
BatchNorm from updating its running statistics.

**Three decisions, not one.** The class with the highest probability is one output. The melanoma
alert has its own threshold because missing one costs more than a false alarm. Low confidence
returns "refer". All thresholds are set on validation and reported on test; test sensitivity can
land below the 90% target, and the table shows what it was.

**Explanations.** Grad-CAM follows one class. Attention rollout does not depend on the class at all,
so the two maps are not directly comparable. The deletion test asks the same thing of both: does
hiding the highlighted 20% lower confidence more than hiding a shifted copy of the same mask?

## Question answering

**LoRA settings.** LoRA learns a low-rank update `B·A`, scaled by `alpha / r`, beside frozen weights.

| Setting | Value | Why it matters |
|---|---|---|
| `r` | 16 | Capacity of the update. Answering with one letter needs little; higher rank overfits sooner |
| `lora_alpha` | 32 | Scales the update by 2. Changing it acts much like changing the learning rate |
| `target_modules` | q, k, v, o projections | Changes what the model attends to and keeps the MLP weights fixed, which limits how much can be memorised |
| `lora_dropout` | 0.05 | Light regularisation on 10,000 examples |

**Training settings.** The learning rate of 1e-4 is higher than usual for full fine-tuning because
few weights move. Cosine decay avoids large late steps. Up to three epochs, stopping when dev loss
rises.

**Reading the curve.** The loss covers only the answer letter, so it has a reference point: a model
that knows only the letter frequencies scores about ln 4 = 1.39. A curve that flattens there has
learnt the format and no medicine, however smooth it looks. A skewed answer
key lowers that floor, which is one more reason to audit the key first.

**Memory.** Gemma scores 262k possible tokens at every position, but this task needs one position.
Batches are left-padded so that only that one is computed. On the real 270M architecture with
300-token prompts (CPU, 32-bit) this cut memory from 1.29 GB to 0.33 GB per training example and
halved the step time, with the same loss.

**Which system is more clinically appropriate?** Accuracy on exam questions cannot answer that. A
model that replies with a bare letter gives a clinician nothing to check. Retrieval is the more
promising direction because its sources can be shown.

**Retrieval.** BM25 finds exact terms such as drug names. Dense retrieval finds paraphrases.
Reciprocal rank fusion merges them by rank, so their scores need no common scale. The corpus is
training explanations only.

## Next steps, in order of expected value

1. Retrain on a lesion-disjoint split of DermaMNIST and report the drop.
2. Repeat with three seeds and report the spread, since some classes have under 30 test images.
3. Measure retrieval by itself (recall@k on labelled passages) before tuning prompts.
4. Try a larger base model. At 270M parameters, knowledge is likely to be the limit.
