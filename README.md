# Frozen Features for Image Quality Assessment

Code and data for **"Frozen Features for Image Quality Assessment: What Minimal Training Buys and Where It
Stops"** (Rashad Basharat, 2026). Preprint: [doi:10.5281/zenodo.25097641](https://doi.org/10.5281/zenodo.25097641).

How far can image quality assessment go by reading a frozen model better, with no GPU required? This repository
reads three depths of a frozen SigLIP2 encoder and fits a closed-form kernel ridge regression on top. Once
features are stored, fitting a new quality rule is a CPU refit of seconds, not a training run.

| KonIQ-10k official test split | SRCC |
|---|---|
| This reader (frozen SigLIP2, three depths, closed form) | **0.948** |
| Plain linear ridge on the same features | 0.943 |
| Released OneAlign checkpoint, rerun on the same images | 0.941 |
| Published Q-Align, DeQA-Score, TeMu-IQA | 0.940 to 0.946 |
| LoRA fine-tune of the same encoder | 0.958 |

Reading three depths instead of one middle block also helps on two datasets not used in design (KADID-10k
+0.038, UHD-IQA +0.028). The limit is synthetic distortion: within one distortion type and strength, the
reader orders images only weakly. The paper has the details, intervals and limits.

## What is here

- [`frozen-iqa/`](frozen-iqa/): the package. Feature extraction, the closed-form reader, evaluation, a CLI and a
  KonIQ-10k quickstart (including a 1,000-image path that runs on a laptop CPU). Start with its
  [README](frozen-iqa/README.md).
- [`supplement/`](supplement/): per-image predictions, splits and stored summaries behind the paper's tables.
  `python frozen-iqa/scripts/rebuild_tables.py --all` recomputes or cross-checks every table cell;
  [`TABLE_SOURCES.md`](supplement/TABLE_SOURCES.md) says which.

All datasets are public and are not bundled; you download them yourself. Model revisions are pinned in
`frozen-iqa/src/frozen_iqa/config.py`.

## Quick start

```bash
cd frozen-iqa
pip install -e .
python examples/koniq_quickstart.py --images PATH/TO/koniq10k/1024x768 --csv PATH/TO/koniq10k_distributions_sets.csv --subset 1000
```

## Citation

```bibtex
@misc{basharat2026frozen,
  author    = {Basharat, Rashad},
  title     = {Frozen Features for Image Quality Assessment: What Minimal Training Buys and Where It Stops},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25097641},
  note      = {Preprint}
}
```

Code: MIT licence. Paper and data: CC BY 4.0.
