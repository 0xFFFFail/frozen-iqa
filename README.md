# Frozen Features for Image Quality Assessment

Code and data for **"Frozen Features for Image Quality Assessment: What Minimal Training Buys and Where It
Stops"** (Rashad Basharat, 2026). Preprint: [doi:10.5281/zenodo.25097640](https://doi.org/10.5281/zenodo.25097640).

How far can image quality assessment go by reading a frozen model better, with no GPU required? This repository
reads three depths of a frozen SigLIP2 encoder and fits a closed-form kernel ridge regression on top. With cached
features, the measured CPU refit took 13 seconds at fixed settings (available through Python) or 2.3 minutes
with the full settings grid (used by the CLI).

| KonIQ-10k official test split | SRCC |
|---|---|
| This reader (frozen SigLIP2, three depths, closed form) | **0.948** |
| Plain linear ridge on the same features | 0.943 |
| Released OneAlign checkpoint (8B), rerun on the same images | 0.941 |
| Released Q-ReAlign Pro checkpoint (9B), rerun on the same images | 0.950 (difference within noise) |
| Published Q-Align, DeQA-Score, TeMu-IQA (CLIP-L) | 0.940 to 0.946 |
| Published TeMu-IQA with a larger encoder (ViT-H) | 0.951 |
| LoRA fine-tune of the same encoder | 0.958 |

The official KonIQ-10k test split informed recipe design. KADID-10k and UHD-IQA were held out from design.

Reading three depths instead of one middle block also helps on two datasets not used in design (KADID-10k
+0.038, UHD-IQA +0.028). The limit is synthetic distortion: within one distortion type and strength, the
reader orders images only weakly. The paper has the details, intervals and limits.

## What is here

- [`frozen-iqa/`](frozen-iqa/): the package. Feature extraction, the closed-form reader, evaluation, a CLI and a
  KonIQ-10k quickstart (including a 1,000-image path that runs on a laptop CPU). Start with its
  [README](frozen-iqa/README.md).
- [`supplement/`](supplement/): per-image predictions, splits and stored summaries behind the paper's tables.
  `python frozen-iqa/scripts/rebuild_tables.py --all` reports 92 recomputed, 67 stored and 10 quoted entries across
  the tables and selected prose. [`TABLE_SOURCES.md`](supplement/TABLE_SOURCES.md) records the coverage.

Download the images from their dataset owners. The package pins SigLIP2 in `frozen-iqa/src/frozen_iqa/config.py`.
See the paper's reproducibility section for the other model revisions.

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
  doi       = {10.5281/zenodo.25097640},
  note      = {Preprint}
}
```

## Licence and dataset attribution

The [MIT licence](frozen-iqa/LICENSE) covers our code and derived predictions only. Dataset labels remain under
their owners' terms. The [supplement README](supplement/README.md#dataset-attribution) describes the fields and
how they were packaged.

| Dataset | Citation | Label terms |
|---|---|---|
| KonIQ-10k | Hosu, Lin, Szirányi and Saupe, *An Ecologically Valid Database for Deep Learning of Blind Image Quality Assessment*, IEEE TIP (2020). [Paper](https://doi.org/10.1109/TIP.2020.2967829) | [CC BY 4.0 for non-image data](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-2435) |
| SPAQ | Fang, Zhu, Zeng, Ma and Wang, *Perceptual Quality Assessment of Smartphone Photography*, CVPR (2020). [Paper](https://doi.org/10.1109/CVPR42600.2020.00373) | [See the dataset's terms](https://github.com/h4nwei/SPAQ) |
| KADID-10k | Lin, Hosu and Saupe, *KADID-10k: A Large-scale Artificially Distorted IQA Database*, QoMEX (2019). [Paper](https://doi.org/10.1109/QoMEX.2019.8743252) | [See the dataset's terms](https://database.mmsp-kn.de/kadid-10k-database.html) |
| UHD-IQA | Hosu, Agnolucci, Wiedemann, Iso and Saupe, *UHD-IQA Benchmark Database: Pushing the Boundaries of Blind Photo Quality Assessment* (2024). [Paper](https://arxiv.org/abs/2406.17472) | [See the dataset's terms](https://database.mmsp-kn.de/uhd-iqa-benchmark-database.html) |
