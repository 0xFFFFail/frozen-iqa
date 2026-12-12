# Supplement: tables of the paper

Per-image predictions, labels, manifests and a verifier for the paper's Tables 1 to 6, B1, B2, C1, D1, E1 and F1 and the numbers it prints in running text.

    python ../frozen-iqa/scripts/rebuild_tables.py --all            # about 2 minutes on 4 CPU threads, under 4 GB
    python ../frozen-iqa/scripts/rebuild_tables.py --all --table 4  # one table (1 to 6, B1, B2, C1, D1, E1, F1) or the text numbers (prose)

The script prints each printed number beside the value it finds, marked RECOMPUTED (rebuilt from per-image predictions), READ (a stored
summary, not reproduced) or QUOTED (printed in a cited paper, never checked), and exits with status 1 on any difference at the printed
precision. `TABLE_SOURCES.md` lists, for every table, the source of each cell group and what was and was not kept.

- `data/common/`: KADID-10k labels (public MOS, rating standard deviation, reference, distortion type and level).
- `data/table1/ ... table6/` and `tableB2/` (folders named after the paper's tables that use them; Tables B1, C1, E1 and F1 are read from stored summaries): per-image predictions with photo ids, public MOS and the group ids used for resampling.
- `data/manifests/`: the KonIQ-10k training list (7,046 photos), the Table E1 held pool (1,524), the test references of the ten KADID-10k splits,
  the development and held reference partition (`data/table6/partition.json`), and the KADID-10k ratings with the half-panel assignments.
- `data/stored_summaries.json`: the READ values, each with the result file and field it was copied from.

## Dataset attribution

The repository's [MIT licence](../frozen-iqa/LICENSE) covers our code and derived predictions only. Dataset
labels remain under their owners' terms. The supplement selects and reorders rows for the reported splits,
adds dataset prefixes to image IDs, and packages the labels alongside predictions or manifests.

| Dataset and fields | Citation | Label terms |
|---|---|---|
| KonIQ-10k (MOS) | Hosu, Lin, Szirányi and Saupe, *An Ecologically Valid Database for Deep Learning of Blind Image Quality Assessment*, IEEE TIP (2020). [Paper](https://doi.org/10.1109/TIP.2020.2967829) | [CC BY 4.0 for non-image data](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-2435) |
| SPAQ (MOS and five attribute scores) | Fang, Zhu, Zeng, Ma and Wang, *Perceptual Quality Assessment of Smartphone Photography*, CVPR (2020). [Paper](https://doi.org/10.1109/CVPR42600.2020.00373) | [See the dataset's terms](https://github.com/h4nwei/SPAQ) |
| KADID-10k (MOS, rating standard deviations, individual ratings, and distortion metadata) | Lin, Hosu and Saupe, *KADID-10k: A Large-scale Artificially Distorted IQA Database*, QoMEX (2019). [Paper](https://doi.org/10.1109/QoMEX.2019.8743252) | [See the dataset's terms](https://database.mmsp-kn.de/kadid-10k-database.html) |
| UHD-IQA (MOS) | Hosu, Agnolucci, Wiedemann, Iso and Saupe, *UHD-IQA Benchmark Database: Pushing the Boundaries of Blind Photo Quality Assessment* (2024). [Paper](https://arxiv.org/abs/2406.17472) | [See the dataset's terms](https://database.mmsp-kn.de/uhd-iqa-benchmark-database.html) |

The 7,046-photo KonIQ-10k manifest follows the training selection released with [Q-Align](https://github.com/Q-Future/Q-Align).
The KADID-10k half-panel manifest adds the panel assignments used in the paper alongside the source ratings.
