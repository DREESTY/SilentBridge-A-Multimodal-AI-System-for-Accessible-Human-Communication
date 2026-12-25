# Datasets

No data is committed to this repository. The scripts download from the original
hosts, resume after interruptions and check MD5 sums.

| Dataset | Used for | Size | Licence | Status here |
|---|---|---|---|---|
| [INCLUDE](https://zenodo.org/records/4010759), as [OpenHands poses](https://zenodo.org/records/6674324) | Sign recognition, practice references | 663 MB (poses), 57 GB (video) | CC BY 4.0 | Used. Poses for training, a few videos for checking the app |
| [GRID](https://zenodo.org/records/3625687) | Lip reading, fusion | about 400 MB per speaker | CC BY 4.0 | Used, a subset of speakers |
| [iSign](https://huggingface.co/datasets/Exploration-Lab/iSign) | Continuous ISL translation | over 100,000 clips | CC BY-NC-SA 4.0, access request with personal details | Studied, not used |
| [LRS2](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs2.html) | Open-vocabulary lip reading | large | Non-commercial academic research, signed agreement with the BBC | Not used |

## INCLUDE

4,292 listed recordings of single ISL signs in 15 categories, performed by deaf
students of St. Louis School for the Deaf, Adyar, Chennai. The OpenHands release
from AI4Bharat contains MediaPipe Holistic landmarks for them. After removing clips
without a usable pose, 4,257 clips of 262 signs remain (273,515 frames).

**The published split leaks.** Signers repeated each sign several times in a row,
and the test list was drawn from the same sittings as the training list. Grouping
clips by camera file number shows that 92.3% of test clips have a take from the same
sitting in training. We therefore also use a **take-disjoint** split:

| Split | Train | Validation | Test | Test clips sharing a sitting with training |
|---|---|---|---|---|
| Published | 3,058 | 383 | 816 | 92.3% |
| Take-disjoint | 2,795 | 582 | 880 | 0% |

INCLUDE has no signer labels, so a person can still appear in both parts of the
take-disjoint split with a different sitting. Two signs were recorded in a single
sitting and can't be tested this way, which leaves 260 tested signs.

`backend/app/assets/reference_signs.npz` holds one landmark clip per sign, derived
from INCLUDE and shared under the same CC BY 4.0 licence. The learning pages play
them.

## GRID

1,000 three-second videos per speaker of British English command sentences with a
fixed grammar and 51 words, for example "place blue at F nine now". The models never get
the audio track.

We use speakers 1 to 5. Speaker 3 is kept out of training completely. Of the other
four speakers' sentences, 8% go to validation and 8% to testing, and none of those is
spoken by anyone in training. See `split_indices` in
[grid.py](../backend/app/ml/lipreading/datasets/grid.py).

**A filing error in the archive.** The transcripts that belong to the videos in `s5.zip`
are in the folder `s6` of `alignments.zip`. File names are unique across all 34
speakers, so we match by name. Word timings agree with the start and end of sound in a
sample of those videos (correlations 0.69 and 0.83; speaker 4, filed correctly, gives
0.93 and 0.75). Only this check used the audio.

## Why not iSign, LRS2 or AV-HuBERT

- **iSign** pairs signed videos with English sentences. It suits translation of
  continuous signing, which this project doesn't claim to do, and its access form
  asks for personal details that only you can decide to give.
- **LRS2** needs a signed agreement with BBC Research & Development.
- **AV-HuBERT** ([licence](https://github.com/facebookresearch/av_hubert/blob/main/LICENSE))
  allows non-commercial research only and excludes production use, so its
  checkpoints aren't bundled in an MIT-licensed app.

## Commands

```bash
export SILENTBRIDGE_DATA_DIR=/path/with/space   # default: ./data
python scripts/download_data.py --list
scripts/download_data.sh 1 2 3 4 5              # INCLUDE poses and five GRID speakers
python scripts/preprocess.py sign
python scripts/preprocess.py lip --speakers 1 2 3 4 5
```

Single INCLUDE videos, without the full archive:

```bash
python scripts/fetch_include_videos.py Greetings hello thank-you
```
