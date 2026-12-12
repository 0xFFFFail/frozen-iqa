# KonIQ-10k quickstart

KonIQ-10k is public; you download it yourself (nothing is bundled here). You need the 1024x768 images and the
file `koniq10k_distributions_sets.csv` (columns `image_name`, `MOS`, `set`, with `set` = training / validation /
test: the official split).

```bash
pip install -e .
python examples/koniq_quickstart.py --images PATH/TO/1024x768 --csv PATH/TO/koniq10k_distributions_sets.csv
```

The script extracts features for every image, fits the reader on the official **training** images (the reader
tunes its own width and penalty by inner cross-validation, so the validation images are not needed), scores
everything and reports SRCC and PLCC on the official **test** images. It writes `quickstart_out/`
(`features.npz`, `model.npz`, `scores.csv`, `test_predictions.npz`). Extraction resumes if interrupted.

The same by hand with the CLI:

```bash
frozen-iqa extract --images PATH/TO/1024x768 --out feats.npz
frozen-iqa fit   --feats feats.npz --labels koniq10k_distributions_sets.csv --id-col image_name --score-col MOS --where set=training --out model.npz
frozen-iqa score --model model.npz --feats feats.npz --out scores.csv
```

## Fast path: 1,000 images

```bash
python examples/koniq_quickstart.py --images PATH/TO/1024x768 --csv PATH/TO/koniq10k_distributions_sets.csv --subset 1000
```

This takes a seeded random 1,000 images of the full set, keeping their official split membership
(about 700 training, 100 validation, 190 test). The fit takes about 10 seconds. Extraction is the cost: see the
timings below. With a small test split the SRCC is noisy (one run gave 0.92 on 189 test images); do not read it
against the full-set number.

## Expected results

Official split, 2,015 test images, SRCC:

| Run | Training images | Test SRCC | Test PLCC |
|---|---|---|---|
| Reference run (research code, stored predictions) | 7,046 | 0.9478 | |
| This package, refit on the same features | 7,058 (all official training images) | 0.9479 | 0.955 |

To replay the paper's Q-Align training selection, read the `id` column of
[`koniq_training_list.csv`](../../supplement/data/manifests/koniq_training_list.csv), remove `koniq:` and append
`.jpg` to join against the official CSV's `image_name`, then give the quickstart a copy of the official CSV with
those 7,046 training rows in manifest order and all official test rows. With the reference features, this reproduces the
2,015 stored test predictions to 8e-12.

## Measured timings

One desktop: RTX 5090, 8-core / 16-thread CPU, 32 GB RAM, fp32, PyTorch 2.13, 16 BLAS threads.

| Step | Time |
|---|---|
| Extraction, GPU | 29 images/s (about 6 minutes for all 10,073 images), plus 7 s to load the encoder (40 s the first time, from a slow disk) |
| Extraction, CPU only (same desktop) | 0.7 images/s: about 23 minutes for the 1,000-image subset. A laptop CPU will be slower: plan on 30 to 60 minutes. |
| Fit, 7,058 images, full inner-CV grid (3 widths x 5 penalties x 5 folds) | 120 s, then 8 s for the final fit |
| Refit at a known setting (7,046 images) | 8 to 11 s |
| Fit, 707 images, full grid | 9 s |
| Score 10,073 images from saved features | 8 s |

Extraction dominates, and it is paid once per image: after that, a refit on new labels is seconds (known
setting) to two minutes (full grid at this size). The fit cost grows with the cube of the number of labelled
images and needs about 3 GB of memory at 7,000 labels (measured peak).
