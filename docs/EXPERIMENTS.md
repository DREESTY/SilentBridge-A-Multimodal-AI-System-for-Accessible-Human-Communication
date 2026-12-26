# Experiments

Tables are written from `backend/models/registry.json` by `scripts/update_results.py`.
Settings are in `backend/configs`, seeds are fixed (7), and every run was logged to
MLflow. Hardware: a laptop with an Intel i5-1135G7 and no usable GPU.

**Rules.** Models, thresholds and decoder settings are chosen on validation data. The
test split is for the final figures.

## 1. Sign recognition

### The published split overstates accuracy

92.3% of INCLUDE's test clips have a take of the same sign from the same sitting in the
training list. A model can score by remembering the sitting. Our main results use a
split where no sitting is shared ([how](DATASETS.md#include)).

**Take-disjoint split, 880 test clips:**

<!-- results:sign -->
| Model | Accuracy (95% interval) | At webcam framing | Precision | Recall | Macro F1 | Top 5 | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BiLSTM | 69.9% (66.8 to 73.0%) | 69.1% | 66.7% | 71.2% | 65.9% | 90.7% | 12 ms |
| Random forest | 58.3% (55.1 to 61.4%) | 56.0% | 55.4% | 60.9% | 53.4% | 83.5% | 89 ms |
| Transformer (served) | 76.9% (74.2 to 79.8%) | 75.3% | 75.0% | 77.2% | 73.1% | 94.9% | 13 ms |
<!-- /results -->

**Published split, 816 test clips, for comparison with other work only:**

<!-- results:sign-official -->
| Model | Accuracy (95% interval) | At webcam framing | Precision | Recall | Macro F1 | Top 5 | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BiLSTM | 93.5% (91.8 to 95.1%) | 93.9% | 94.3% | 93.3% | 92.8% | 99.1% | 7 ms |
| Random forest | 91.5% (89.6 to 93.3%) | 91.4% | 91.6% | 91.2% | 90.4% | 98.9% | 23 ms |
| Transformer | 95.7% (94.2 to 97.1%) | 95.3% | 95.9% | 95.7% | 95.2% | 99.3% | 7 ms |
<!-- /results -->

The same Transformer drops from 95.7% to 76.9% when no test clip shares a recording session
with training. The published split mostly measures how well a model remembers a session.

### Idle hands broke webcam use

INCLUDE shows signers from head to knee. An idle hand hangs in view about 3.4 shoulder
widths below the shoulders. A webcam picture ends after 1 to 2 widths, so there the same
hand is missing. A first BiLSTM with 70.3% validation accuracy fell sharply when we
cropped the validation clips the way a webcam would:

| Picture ends below the shoulders at | 2.5 widths | 2.0 | 1.5 | 1.2 | 1.0 |
|---|---|---|---|---|---|
| Validation accuracy | 53.8% | 52.4% | 48.7% | 49.1% | 47.4% |

Two changes fixed it: hands below 2.2 shoulder widths now count as absent everywhere,
and half of the training clips are cropped at a random height. Results are now
reported for both framings, and the gaps for the BiLSTM and the Transformer are under two points. The same
change raised the practice scorer's AUC from 0.857 to 0.914.

### How sure is sure enough

The first threshold aimed for 95% right answers on validation, and the BiLSTM then
answered only about a quarter of the time (the Transformer 45%). With a target of 90%:

<!-- results:acceptance -->
| Model | Threshold | Signs answered | Answers that are right | Calibration error |
| --- | --- | --- | --- | --- |
| BiLSTM | 0.81 | 55.6% | 87.1% | 0.084 |
| Random forest | 0.29 | 28.0% | 81.7% | 0.340 |
| Transformer (served) | 0.64 | 68.5% | 89.1% | 0.047 |
<!-- /results -->

When the Transformer isn't sure, the right sign is among its three suggestions in 81% of
those test clips (77% at webcam framing). The app shows them as buttons.

### Live recognition

Whole recordings are played one after another through the streaming decoder. It has to
find where each sign starts and ends by itself.

<!-- results:streaming -->
| Frames per second | Recognised | “Not sure” | Wrong words per sign | Delay |
| --- | --- | --- | --- | --- |
| 25 | 55.7% | 34.0% | 0.10 | 0.36 s |
| 12 | 52.0% | 38.0% | 0.10 | 0.42 s |
| 7 | 46.3% | 43.0% | 0.11 | 0.43 s |
<!-- /results -->

Tuning on 150 validation clips, with the BiLSTM, changed two things. Mixing earlier, half-finished
predictions into the final answer lowered recognition (32.0% against 34.7% at 12 frames
per second), so it was removed. Early answers while the hands are still up are held back
for 2.5 seconds, which made no difference on these clips and protects signs made of two
parts.

Real INCLUDE test videos were also sent through the browser's tracker and the running
API with `frontend/scripts/check-live-signs.mjs`. "Hello", "thank you" and "how are you"
were recognised at 25 and 12 frames per second. "Good morning" was read as "good", which
is also the model's usual mistake on the test split. Four videos are a check that the parts fit together, not a measurement.

### Tracking speed in the browser

Measured on the development laptop, on battery and with other work paused:

| Method | Time per frame |
|---|---|
| Holistic model, CPU, page thread | 474 ms |
| Holistic model, GPU | 36 s for the first frame, then stopped |
| Body and hand models, CPU, two workers (used) | about 250 ms |

The laptop was slowed to well under half its normal clock speed by battery saving, so other
computers will be faster. The worker version also keeps the page responsive.

## 2. Lip reading

<!-- results:lip -->
| Model | Speakers | Word error rate (95% interval) | Character error rate | Sentences fully right | Single words right | Loss | Clips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN + BiLSTM | known | 7.2% (6.2 to 8.4%) | 3.0% | 63.3% | 0.0% | 0.10 | 319 |
| CNN + BiLSTM | new | 46.4% (44.9 to 47.9%) | 32.9% | 3.4% | 0.0% | 1.33 | 834 |
| CNN + BiLSTM, fine-tuned | known | 9.2% (7.9 to 10.3%) | 3.7% | 54.2% | 24.5% | 0.14 | 319 |
| CNN + BiLSTM, fine-tuned | new | 56.4% (54.8 to 58.1%) | 39.6% | 1.7% | 12.1% | 1.57 | 834 |
| 3D CNN + Transformer | known | 7.5% (6.4 to 8.6%) | 2.9% | 60.2% | 0.0% | 0.08 | 319 |
| 3D CNN + Transformer | new | 29.6% (28.3 to 30.9%) | 20.1% | 15.8% | 0.0% | 0.85 | 834 |
| 3D CNN + Transformer, fine-tuned (served) | known | 8.8% (7.6 to 10.0%) | 3.3% | 54.9% | 48.3% | 0.09 | 319 |
| 3D CNN + Transformer, fine-tuned (served) | new | 34.7% (33.2 to 36.1%) | 23.9% | 9.7% | 21.2% | 0.94 | 834 |
<!-- /results -->

Learning with CTC alone was slow: after five epochs the baseline still had a 57%
character error rate on validation. GRID publishes when each word is spoken, so training
now adds a small word classifier for each frame, which is dropped afterwards. With it, and
with a fourth training speaker added at the same time, the error was 24% after five
epochs.

**Words shown alone.** Trained on whole sentences only, both networks read no single word
correctly: they invent a full command around it. "Six" became "s e t e at c six again".
Cutting 35% of the training clips down to one to three words helped, but only as a second
stage. Results on validation:

| Training of the CNN + BiLSTM | Sentences, word error | Single words right |
|---|---|---|
| Sentences only | 7.6% | 0% |
| Excerpts from the first epoch | 21.8% | 50.2% |
| Sentences, then 8 epochs with excerpts | 8.6% | 27.3% |

The same second stage took the 3D CNN + Transformer from 0% to 56.4%, at a cost of under
one point on sentences.

The network learned from three-second clips. A shorter clip is therefore held on its first
and last frame up to that length. On 150 single words from validation this raised the
share read correctly from 12% to 48%.

**Shaky and dark video.** The first fine-tuned Transformer broke down here, so the second
stage was repeated with 40% of clips made shaky, or dim and noisy. Word error on 150
validation clips:

| Second stage | Clean | Dark | Far away | Blurred | Low frame rate | Unsteady |
|---|---|---|---|---|---|---|
| Clean video | 7.9% | 67.2% | 10.6% | 11.8% | 9.3% | 84.4% |
| With rough video (served) | 8.7% | 10.6% | 11.3% | 12.7% | 8.9% | 13.9% |

**How the served model was chosen.** The rule was the mean of sentence and single-word
error on clean validation clips. It picks the fine-tuned Transformer among the listed
models. Between its two versions, the rule prefers clean-video training (25.3% against
28.3%). We departed from it for the large gain on rough video, since webcams are rarely
as good as GRID's studio. The weakness was first noticed in the test table, then
confirmed on validation. The dark and unsteady rows of the test table resemble the added
training clips, so they no longer show how the model copes with something unexpected.

**Poor video, word error rate on 200 clips:**

<!-- results:conditions -->
| Video | CNN + BiLSTM, known | CNN + BiLSTM, new | CNN + BiLSTM, fine-tuned, known | CNN + BiLSTM, fine-tuned, new | 3D CNN + Transformer, known | 3D CNN + Transformer, new | 3D CNN + Transformer, fine-tuned (served), known | 3D CNN + Transformer, fine-tuned (served), new |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean | 7.5% | 43.4% | 10.4% | 53.1% | 7.6% | 26.7% | 9.3% | 29.9% |
| Dark | 53.6% | 69.2% | 70.7% | 80.7% | 64.2% | 54.2% | 11.8% | 30.8% |
| Far away | 26.9% | 37.1% | 43.9% | 62.7% | 9.5% | 24.4% | 11.8% | 30.6% |
| Blurred | 32.8% | 38.4% | 56.8% | 66.2% | 10.7% | 25.2% | 12.1% | 29.9% |
| Low frame rate | 9.5% | 43.3% | 11.5% | 54.5% | 9.3% | 28.3% | 9.8% | 30.8% |
| Unsteady | 8.2% | 44.0% | 9.4% | 55.7% | 69.6% | 71.6% | 15.8% | 36.3% |
<!-- /results -->

## 3. Fusion

<!-- results:fusion -->
| Input | Signing only | Lips only | Equal pooling | Tuned pooling | Concatenation | Attention gate |
| --- | --- | --- | --- | --- | --- | --- |
| Clean | 100.0% | 74.2% | 87.5% | 100.0% | 100.0% | 100.0% |
| Sign degraded | 99.8% | 69.2% | 85.5% | 99.8% | 100.0% | 100.0% |
| Lip degraded | 100.0% | 66.5% | 92.2% | 100.0% | 100.0% | 100.0% |
| Both degraded | 99.2% | 63.0% | 90.2% | 99.8% | 100.0% | 100.0% |
| Sign missing | – | 71.0% | 71.0% | 71.0% | 69.5% | 70.5% |
| Lip missing | 100.0% | – | 100.0% | 100.0% | 100.0% | 100.0% |
<!-- /results -->

Signing alone already gets almost every one of these four words right, so fusion has little
room to help when signs are visible. Its value here is in not doing harm: equal pooling
lets poor lip readings spoil good sign readings, and the tuned and learned methods don't.
Without a sign, the learned methods are no better than lips alone. The test has only 10
different sign recordings.

An earlier version scored only the frames around the word. The Transformer writes a word
up to ten frames before it is spoken, so lip reading alone fell to exactly 25%, which is
guessing. All frames are now scored.

Pairs combine a sign clip and a spoken word segment of the same meaning. See the
[model card](MODEL_CARD_FUSION.md) for what this can and can't show.

## Not done

- Quantisation and mixed precision: mixed precision is built in but needs a GPU.
  Quantisation wasn't pursued, since the sign model already takes about 12 ms.
- Large pretrained encoders (AV-HuBERT), for [licence reasons](DATASETS.md#why-not-isign-lrs2-or-av-hubert).
- Tests with people. That is the most important missing evidence.
