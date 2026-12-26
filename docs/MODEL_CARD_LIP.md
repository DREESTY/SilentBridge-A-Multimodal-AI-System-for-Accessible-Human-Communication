# Model card: lip reading

| | |
|---|---|
| **Task** | Silent video of one speaker to English text |
| **Baseline** | 2D CNN on each frame, 2-layer BiLSTM, CTC |
| **Advanced (served)** | 3D convolution stem, 2D CNN, 3-layer Transformer, CTC |
| **Training** | 24 epochs on whole sentences, then 8 with short excerpts and rough video |
| **Input** | Grey 40 × 72 mouth crops at 25 frames per second, cropped to 32 × 64 |
| **Output** | Characters, decoded by a beam search limited to 51 known words, with a calibrated confidence |
| **Training data** | GRID speakers 1, 2, 4 and 5 ([details](DATASETS.md#grid)) |
| **Licence** | MIT for the code. Data: CC BY 4.0 |

**No audio.** OpenCV reads the frames and doesn't open the audio track. The network has
no audio input, in training or in use. During training only, a second output is shown
which word is being said in each frame, from GRID's published timings. It speeds up
learning and is removed from the saved model.

## Intended use

A demonstration of visual speech recognition on short command sentences, and a second
input for fusion. **Not for** reading ordinary conversation, reading people without their
consent, surveillance, evidence, or medical, legal or emergency use.

## Results

Lower is better. "Known" speakers were in training, but the test sentences were not.
"New" is speaker 3, never seen in training. **A new user should expect the "new" row
at best.**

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

### Word error rate by video condition

200 clips per column. Conditions are simulated on the mouth crops. The served model was
also trained on shaky and dim clips, so its "dark" and "unsteady" rows are flattering.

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

## Limits and risks

- **51 words, one grammar.** GRID sentences look like "bin blue at F two now". Anything
  else comes out as the nearest words from that list.
- **Five British English speakers** filmed in a studio, facing the camera. One new speaker
  is far too few to describe how well it works for people in general.
- **Single words** are read correctly about half the time for known speakers and a fifth of
  the time for the new one.
- **Look-alike sounds.** Letters such as B and P look the same on the lips.
- **Confidence** is calibrated on 166 clips of the held-out speaker that aren't in the
  test figures. Below 50%, the app labels the text as a guess.
- **Bias.** Beards, skin tone, accents, age and speech differences weren't measured.

## Why not a large pretrained model

AV-HuBERT is far more accurate on open vocabulary, but its licence allows only
non-commercial research and its fine-tuning data (LRS2, LRS3) needs signed agreements.
See [DATASETS.md](DATASETS.md#why-not-isign-lrs2-or-av-hubert).
