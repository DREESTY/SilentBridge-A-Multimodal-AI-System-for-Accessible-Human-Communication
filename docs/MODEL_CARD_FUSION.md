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
*No trained model yet.*
<!-- /results -->

The method served is the one with the best validation accuracy across all conditions.

## Limits

- **The pairs are artificial.** No public dataset has one person signing ISL and speaking
  at once. Pairing separate recordings shows whether the arithmetic of fusion helps, not
  how well it works for a real person doing both.
- **Four words** is a small test. Differences of a few points can be chance.
- People often mouth differently while signing than while speaking, which these data can't
  show.
