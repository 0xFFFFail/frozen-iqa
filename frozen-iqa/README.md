# frozen-iqa

A frozen encoder plus a closed-form reader: minimal task-specific training, cheap refits.

Image quality is read from a frozen SigLIP2-so400m (NaFlex) encoder. Features are the masked mean over patch
tokens at blocks 8, 11 and 14 (at most 1,024 patches per image). The reader is kernel ridge regression in closed
form, with one Gaussian kernel per block, averaged. There is no gradient training: the encoder is never touched,
and a refit on new labels is a linear solve.

On the official KonIQ-10k split it reaches a test SRCC of about 0.95 (0.948 in our reference run; see
[Expected results](#expected-results)).

## Install

```bash
pip install -e .            # numpy, scipy, torch, transformers, pillow; Python 3.11+
pip install -e ".[test]"    # adds pytest
```

The encoder (`google/siglip2-so400m-patch16-naflex`, pinned revision in `src/frozen_iqa/config.py`) is downloaded
from the Hugging Face Hub on first use, or pass `--model-path` for a local copy of the same revision.

## Use

```bash
frozen-iqa extract --images my_images/ --out feats.npz            # GPU if available, else CPU; resumes if interrupted
frozen-iqa fit     --feats feats.npz --labels labels.csv --out model.npz
frozen-iqa score   --model model.npz --feats feats.npz --out scores.csv
```

`labels.csv` has an `id` column (the image's path relative to the folder, or its file name, with or without
extension) and a `score` column; `--id-col`, `--score-col` and `--where COL=VALUE` adapt other files. `fit`
requires unambiguous filename matches and prints the chosen settings and time taken. Fit and score feature
archives must agree on encoder identity, block order, dimensions and patch budget. Refit readers saved before
feature provenance was recorded, and restart any interrupted extraction left by the earlier package version.
The same steps are Python functions:

```python
import frozen_iqa
frozen_iqa.extract("my_images/", "feats.npz")
reader = frozen_iqa.fit("feats.npz", "labels.csv", "model.npz")
ids, scores = frozen_iqa.score("model.npz", "feats.npz", "scores.csv")
```

`frozen_iqa.fit_reader(X, y)` and `Reader.predict(X)` work on arrays directly (`X` is `[n, 3, 1152]`).
Evaluation helpers are in `frozen_iqa.evaluate`: SRCC/PLCC, paired bootstrap by group, and within-cell SRCC
with the common-fit rule.

### Worked example

[`examples/koniq_quickstart.md`](examples/koniq_quickstart.md) runs KonIQ-10k with its official split,
including a 1,000-image fast path that runs on a laptop CPU. You download the dataset yourself.

## The method in one paragraph

Each block's features are standardised on the fit rows. Each block gets a Gaussian kernel whose width is a
multiplier times the median pairwise distance of the fit rows; the kernels are scaled to unit mean diagonal and
averaged. The width multiplier (shared by the blocks; 0.5, 1, 2) and the ridge penalty (0.1 to 1000) are chosen
together by 5-fold inner cross-validation on the training rows only (least squared error; ties go to the larger
penalty, then the narrower width). The final fit solves `(K + lambda I) a = y - mean(y)` once. Everything is
pinned in `src/frozen_iqa/config.py`.

## Expected results

KonIQ-10k, official split (7,058 training / 2,015 test images), test SRCC:

| | SRCC | PLCC |
|---|---|---|
| This package, full inner-CV grid | 0.948 | 0.955 |

The accompanying paper reports about 0.95. Refitting on the reference run's exact training images and features
reproduces its stored test predictions to 8e-12 (SRCC 0.9478172256 both ways). A 1,000-image subset fits in about
10 seconds; its test SRCC is noisy (0.92 on 189 test images).

Measured timings (RTX 5090 desktop; details in [`examples/koniq_quickstart.md`](examples/koniq_quickstart.md)):
extraction is the cost, 29 images/s on the GPU and 0.7 images/s on an 8-core CPU; a refit at 7,000 labels takes
8 s at a known setting and 2 minutes with the full 3 x 5 x 5-fold grid.

## When to use it

- The criterion changes: a refit on new labels takes seconds to minutes, with no GPU and no training loop.
- You have few labels: the encoder is frozen, so only a small closed-form reader is fitted.
- You keep a feature archive: features are computed once per image and reused for every new reader.
- You want a strong, simple baseline before trying fine-tuning.

## When not to use it

- It is about 0.01 SRCC behind a LoRA fine-tune of the same encoder on KonIQ-10k.
- Within-distortion ranking is a known weakness: on KADID-10k, ranking images that share one distortion type
  and level is where it is weakest.
- Features cost one encoder pass per image (see the timings above): refits are cheap, first-time extraction is not.

## Reproducing a stored number

`scripts/rebuild_tables.py` recomputes SRCC/PLCC from saved prediction files and checks them against a stored
value; see its docstring for the manifest format. The tests in `tests/` run in a few seconds; one optional test
refits on cached real KonIQ-10k features when they are present in `local/` (or `FROZEN_IQA_REAL_DIR`).

`python scripts/rebuild_tables.py --all` reports 92 RECOMPUTED, 67 READ and 10 QUOTED entries from the paper's
tables and selected prose. Quoted values are shown for context. See the [coverage list](../supplement/TABLE_SOURCES.md).
The example quickstart manifest illustrates scoring without expected values.

```bash
pytest
```

## Citation

Basharat, R. (2026). *Frozen Features for Image Quality Assessment: What Minimal Training Buys and Where It Stops.* Preprint, Zenodo. [doi:10.5281/zenodo.25097640](https://doi.org/10.5281/zenodo.25097640). See also [`CITATION.cff`](../CITATION.cff).

## License

MIT.
