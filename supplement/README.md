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

Ids are public dataset ids (`koniq:`, `kadid:`, `spaq:`, `uhdiqa:`). Only public MOS and attribute scores are included.
