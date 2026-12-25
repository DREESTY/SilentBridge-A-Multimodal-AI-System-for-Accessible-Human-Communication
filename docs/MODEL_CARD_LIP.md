# Model card: lip reading

| | |
|---|---|
| **Task** | Silent video of one speaker to English text |
| **Baseline** | 2D CNN on each frame, 2-layer BiLSTM, CTC |
| **Advanced** | 3D convolution stem, 2D CNN, 3-layer Transformer, CTC |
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
*No trained model yet.*
<!-- /results -->

### Word error rate by video condition

200 clips per column. Conditions are simulated on the mouth crops.

<!-- results:conditions -->
*No trained model yet.*
<!-- /results -->

## Limits and risks

- **51 words, one grammar.** GRID sentences look like "bin blue at F two now". Anything
  else comes out as the nearest words from that list.
- **Five British English speakers** filmed in a studio, facing the camera. One new speaker
  is far too few to describe how well it works for people in general.
- **Look-alike sounds.** Letters such as B and P look the same on the lips.
- **Confidence** is calibrated on 166 clips of the held-out speaker that aren't in the
  test figures. Below 50%, the app labels the text as a guess.
- **Bias.** Beards, skin tone, accents, age and speech differences weren't measured.

## Why not a large pretrained model

AV-HuBERT is far more accurate on open vocabulary, but its licence allows only
non-commercial research and its fine-tuning data (LRS2, LRS3) needs signed agreements.
See [DATASETS.md](DATASETS.md#why-not-isign-lrs2-or-av-hubert).
