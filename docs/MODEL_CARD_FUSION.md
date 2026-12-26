# Model card: fusion

| | |
|---|---|
| **Task** | One result from signing and lip reading, by how reliable each is |
| **Compared** | Equal pooling, tuned pooling, feature concatenation, attention gate, and each input alone |
| **Evaluated vocabulary** | The 4 words found in both INCLUDE and GRID: blue, green, red, white |
| **Input** | Scores and embeddings from the served sign and lip models, plus which inputs are present |
| **Training data** | INCLUDE signs paired with GRID word segments of the same word |

## How it is used

The learned model or tuned weights apply when both inputs point to the shared words. In
every other case the app pools the two results by confidence, leaves out a missing input,
and warns when they disagree. Speech can join as a third input through the same pooling.

## Results

Accuracy among the four words. Guessing gives 25%. Test pairs use signs from unseen
recording sessions and a lip-reading speaker never trained on. "Degraded" adds noise and
missing frames.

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

The method served is the one with the best validation accuracy across all conditions.

## Limits

- **The pairs are artificial.** No public dataset has one person signing ISL and speaking
  at once. Pairing separate recordings shows whether the arithmetic of fusion helps, not
  how well it works for a real person doing both.
- **Four words** is a small test. Differences of a few points can be chance.
- People often mouth differently while signing than while speaking, which these data can't
  show.
