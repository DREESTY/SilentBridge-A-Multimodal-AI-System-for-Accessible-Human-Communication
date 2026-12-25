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
*No trained model yet.*
<!-- /results -->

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
| Model | Speakers | Word error rate (95% interval) | Character error rate | Sentences fully right | Loss | Clips |
| --- | --- | --- | --- | --- | --- | --- |
| CNN + BiLSTM (served) | known | 7.2% (6.2 to 8.4%) | 3.0% | 63.3% | 0.10 | 319 |
| CNN + BiLSTM (served) | new | 46.4% (44.9 to 47.9%) | 32.9% | 3.4% | 1.33 | 834 |
<!-- /results -->

Learning with CTC alone was slow: after five epochs the baseline still had a 57%
character error rate on validation. GRID publishes when each word is spoken, so training
now adds a small word classifier for each frame, which is dropped afterwards. With it, and
with a fourth training speaker added at the same time, the error was 24% after five
epochs.

**Words shown alone.** The model had only seen whole sentences, and a word cut out of one
looked to it like the start of a sentence. With 160 colour words from validation clips and
four answers to choose from, it was right 97% of the time in context and 32% alone. Two
changes follow. Single words are now placed between still frames before scoring (56%).
And training now cuts 35% of clips down to one to three words. **The figures here are from
the model trained before that second change**; retraining is still to be done.

**Poor video, word error rate on 200 clips:**

<!-- results:conditions -->
| Video | CNN + BiLSTM (served), known | CNN + BiLSTM (served), new |
| --- | --- | --- |
| Clean | 7.5% | 43.4% |
| Dark | 53.6% | 69.2% |
| Far away | 26.9% | 37.1% |
| Blurred | 32.8% | 38.4% |
| Low frame rate | 9.5% | 43.3% |
| Unsteady | 8.2% | 44.0% |
<!-- /results -->

## 3. Fusion

<!-- results:fusion -->
| Input | Signing only | Lips only | Equal pooling | Tuned pooling | Concatenation | Attention gate |
| --- | --- | --- | --- | --- | --- | --- |
| Clean | 100.0% | 46.8% | 72.2% | 100.0% | 100.0% | 100.0% |
| Sign degraded | 99.8% | 44.2% | 66.5% | 98.0% | 99.8% | 100.0% |
| Lip degraded | 100.0% | 27.3% | 51.0% | 100.0% | 100.0% | 100.0% |
| Both degraded | 99.2% | 25.8% | 54.8% | 99.0% | 99.2% | 100.0% |
| Sign missing | – | 46.5% | 46.5% | 46.5% | 47.8% | 45.8% |
| Lip missing | 100.0% | – | 100.0% | 100.0% | 100.0% | 100.0% |
<!-- /results -->

Signing alone already gets almost every one of these four words right, so fusion has little
room to help when signs are visible. Its value here is in not doing harm: equal pooling
lets poor lip readings spoil good sign readings, and the tuned and learned methods don't.
The test has only 10 different sign recordings.

Pairs combine a sign clip and a spoken word segment of the same meaning. See the
[model card](MODEL_CARD_FUSION.md) for what this can and can't show.

## Not done

- Quantisation and mixed precision: mixed precision is built in but needs a GPU.
  Quantisation wasn't pursued, since the sign model already takes about 12 ms.
- Large pretrained encoders (AV-HuBERT), for [licence reasons](DATASETS.md#why-not-isign-lrs2-or-av-hubert).
- Tests with people. That is the most important missing evidence.
