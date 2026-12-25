# Model card: sign recognition

| | |
|---|---|
| **Task** | One of 262 isolated Indian Sign Language signs from body and hand landmarks |
| **Candidates** | Random forest, BiLSTM with attention pooling, 3-layer Transformer |
| **Input** | 32 frames × 196 features: 13 upper-body points and both hands relative to the shoulders, each hand's own shape, and whether it is visible |
| **Output** | A sign with calibrated confidence, or "not sure" with three suggestions |
| **Training data** | INCLUDE, 2,795 recordings, take-disjoint split ([details](DATASETS.md#include)) |
| **Licence** | MIT for the code. Data: CC BY 4.0 |

## Intended use

Learning signs, and short exchanges where both people can check the text. **Not for**
medical, legal or emergency communication, monitoring people, or judging someone's
signing ability.

## Results

880 test recordings of 260 signs. None shares a recording session with the training data.

<!-- results:sign -->
| Model | Accuracy (95% interval) | At webcam framing | Precision | Recall | Macro F1 | Top 5 | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BiLSTM | 69.9% (66.8 to 73.0%) | 69.1% | 66.7% | 71.2% | 65.9% | 90.7% | 12 ms |
| Random forest | 58.3% (55.1 to 61.4%) | 56.0% | 55.4% | 60.9% | 53.4% | 83.5% | 89 ms |
| Transformer (served) | 76.9% (74.2 to 79.8%) | 75.3% | 75.0% | 77.2% | 73.1% | 94.9% | 13 ms |
<!-- /results -->

The model served is the one with the best *validation* macro F1.

### When it answers

The app adds a word only above a confidence threshold, set where validation answers are
90% right.

<!-- results:acceptance -->
| Model | Threshold | Signs answered | Answers that are right | Calibration error |
| --- | --- | --- | --- | --- |
| BiLSTM | 0.81 | 55.6% | 87.1% | 0.084 |
| Random forest | 0.29 | 28.0% | 81.7% | 0.340 |
| Transformer (served) | 0.64 | 68.5% | 89.1% | 0.047 |
<!-- /results -->

### Live use

Test recordings played through the streaming decoder one after another at webcam
framing, which is harder than classifying trimmed clips:

<!-- results:streaming -->
| Frames per second | Recognised | “Not sure” | Wrong words per sign | Delay |
| --- | --- | --- | --- | --- |
| 25 | 55.7% | 34.0% | 0.10 | 0.36 s |
| 12 | 52.0% | 38.0% | 0.10 | 0.42 s |
| 7 | 46.3% | 43.0% | 0.11 | 0.43 s |
<!-- /results -->

## Limits and risks

- **Few signers.** INCLUDE comes from a small group of students at one school in Chennai
  and has no signer labels. Accuracy on new signers is unknown and probably lower.
- **Single signs.** Facial expression, mouthing, grammar and signing space are ignored.
  A string of recognised signs isn't a translation.
- **Look-alikes.** Some pairs differ mainly in detail the landmarks miss, or are near
  synonyms, such as Female and Woman or Male and Man. The app's insights page lists them.
- **Compound signs.** If the hands drop midway, the parts can be read as separate signs:
  a test video of "good morning" was read as "good".
- **Frame rate.** Below about 10 frames per second, short signs lose the frames that
  tell them apart.
- **Regional variants** differ from the Chennai signs in the data.
- **Bias.** Performance by age, skin tone or gender wasn't measured. The data has no such
  labels.

## Practice scoring

The learning pages don't use this classifier's confidence as a grade. They align the
attempt with real recordings by dynamic time warping. On 880 test recordings, the right
sign outscored a different sign with an AUC of 0.914. The right sign reached the pass
mark of 60 in 93% of cases, and a wrong sign in 35%, so the score is a
guide and not a test. For 18 of 262 signs the method separates poorly, and the app says
so instead of scoring.
