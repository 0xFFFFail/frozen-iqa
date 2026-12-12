# Table sources

Sources for the entries checked from Tables 1 to 6, B1, B2, C1, D1, E1 and F1 of the paper and selected prose. The expected values follow revision 9 with the SPAQ and UHD-IQA protocol corrections below.

Three statuses, printed beside every cell:

- **RECOMPUTED** — rebuilt by the script from per-image predictions and labels in `data/`. SRCC and PLCC are recomputed; paired differences and intervals are recomputed with the paper's resampling (2,000 draws; one weight per group, shared by every arm of a comparison and by every split of a multi-split result; 2.5 and 97.5 percentiles; SRCC computed within each split, then averaged). The seed of each cell group is listed below.
- **READ** — a number taken from a stored summary (`data/stored_summaries.json`, which names the result file and field each value came from). The predictions behind it were not kept, so the script shows only that the paper quotes the stored value. A READ cell is not reproduced.
- **QUOTED** — printed in a cited paper; never rerun, never checked.

The script compares RECOMPUTED and READ values with the expected text at the printed precision (half-up rounding) and exits with status 1 on any difference.

Result files are named relative to the (unreleased) result tree. The `prose` group (`--table prose`) checks the entries listed by section at the end.

## Table 1. KonIQ-10k official test (n = 2,015)

| Cells | Status | Source |
|---|---|---|
| K+depth 0.948 [0.942, 0.953]; linear ridge, MLP head, both LoRA seeds and LoRA's head alone (SRCC and K+depth minus each); OneAlign 0.941 [0.934, 0.947] and K+depth minus OneAlign +0.0068 [+0.0019, +0.0118] | RECOMPUTED | `data/table1/koniq_test_predictions.npz`, arms `pred__kdepth`, `pred__linear`, `pred__mlp`, `pred__lora_seed1`, `pred__lora_seed2`, `pred__head_adapters_off`, `pred__onealign`; groups = the 2,015 duplicate-linked groups; seed 9011. Arm sources: the K+depth refit recorded in `round16b/round16b_g2_ids.json`; `round16b/round16b_g2_mlp.json`; `round16b/round16b_g2_lora_final.json` (LoRA seed 16201) and `round16b/round16b_g2_lora_final_spread.json` (seed 16202); `round18a/round18a_c3_head.json`; the released OneAlign checkpoint's scores (`round16b/round16b_g3.json`) |
| K 0.939 [0.933, 0.945]; K+both 0.948 [0.943, 0.953] | READ | `round15/round15_r153.json`, `test_reads`. No per-photo K or K+both predictions were kept |
| Q-Align, DeQA-Score, TeMu-IQA-S and -I (printed) | QUOTED | printed in the cited papers |

## Table 2. Fixed recipe on each dataset's own training labels

| Cells | Status | Source |
|---|---|---|
| KADID-10k K, K+depth, depth gain | RECOMPUTED | `data/table2/kadid_ten_splits.npz` (ten 65 / 16 reference splits, 2,000 test photos each; copied from `round18a/round18a_c1_kadid_{0..9}.npz`, which match `round16` split 0 exactly); one weight per reference over the 71 references that are tested at least once; seed 16190 |
| UHD-IQA K, K+depth, depth gain | RECOMPUTED | `data/table2/uhd_test.npz` (900 official test photos in 900 linked groups, with 900 draws per bootstrap replicate from these test groups); seed 16191 |
| SPAQ K, K+depth, depth gain, K+depth minus K+both | RECOMPUTED | `data/table2/spaq_ten_splits.npz` (ten 80 / 20 splits from `round16/snap/round16_preds_spaq_s{0..9}.npz`). In each split, keep the lexicographically smallest dataset photo ID in each tested linked group (2,160 photos per split). A group's bootstrap weight is shared across splits and arms. Seed 16192 |
| KADID-10k and UHD-IQA, K+depth minus K+both | READ | `round16/round16_r162v.json`. The UHD-IQA interval uses the archived full-archive resampling because the paired K+both predictions are absent from the supplement. K+both predictions were kept for one KADID split only |
| LIVE Challenge, all four cells | READ | `round16/round16_r163v.json`, `sets.clive.home`. LIVE Challenge predictions were not kept |

## Table 3. Depth against the best single depth

All six cells are RECOMPUTED from the `pred__best_single` and `pred__K+depth` arms of the Table 2 files (`round18a/round18a_c1_*.npz`): each dataset's best-single-depth SRCC and interval, the K+depth column (point values, 0.882 and 0.795) and K+depth minus the comparison. Seeds 16190 (KADID-10k) and 16191 (UHD-IQA).

## Table 4. SPAQ readers on a generic and a KonIQ-10k-adapted encoder

All 12 cells (generic and adapted means and gains) are RECOMPUTED from `data/table4/spaq_adaptation_ten_splits.npz` (`round19/units/r193_s{0..9}`). Each split uses the same 2,160 representatives as Table 2 for every arm and target, with one weight per linked group shared across splits (seed 16192). Attribute rows are the mean of the five attributes' SRCCs.

## Table 5. K+depth on KADID-10k beside published scores

| Cells | Status | Source |
|---|---|---|
| Q-Align's split 0.869 [0.837, 0.906] and its difference | RECOMPUTED | `data/table5/kadid_qalign.npz`; 16 test references resampled, seed 20190 |
| LoDa's split generator, median 0.895; 70 / 10 / 20 reference splits, median 0.859; differences from printed scores | RECOMPUTED | `data/table5/kadid_loda.npz`, `kadid_ref701020val.npz`; the median of ten per-split SRCCs. A difference is the recomputed score minus the quoted printed score |
| Printed Q-Align, LoDa, ARNIQA, CONTRIQUE, LGDM | QUOTED | printed in the cited papers; never rerun |

## Table 6. A no-pixel lookup against the frozen reader, held references

| Cells | Status | Source |
|---|---|---|
| Lookup: image-level SRCC 0.940 [0.933, 0.948]; pick regret 0.16 [0.12, 0.20]; SRCC between cells 0.996 | RECOMPUTED | rebuilt from `data/common/kadid_labels.csv` (public MOS) and `data/table6/partition.json`: the mean score per type x level over the 40 development references, applied to the 41 held references; reference weights, seed 18290 |
| K+depth (all five rows); the raters' half-panel agreement | READ | `round18a/round18a_c2.json`, `round19/r191_promoted.json`. The reader's per-photo predictions on the held references, and the per-rating panel computations, were not rebuilt. The ratings and half-panel assignments are in `data/manifests/kadid_half_panels.npz`, but the script does not recompute the panel agreement from them |
| Lookup, within a cell: "undefined (constant)" | not checked | no number is printed |

## Table B1. Depth against one-depth readers and other combinations (KonIQ-10k, out of fold)

All 13 cells are READ from `round16/round16_r165v.json`. The out-of-fold predictions were not kept, so nothing is recomputed. Differences for the concatenation and mean-of-three rows are stored as comparison minus K+depth; the script reverses the sign and the interval. The K+depth column (0.948) is the stored out-of-fold K+depth read, checked once per row.

Table B1 averages SRCC computed separately in the five outer folds (K 0.936070, K+depth 0.947524). Appendix A reports SRCC after pooling the 7,046 out-of-fold predictions from the recipe-selection run (`round15/round15_r153.json`, `selection_side.reads_point`, K 0.9354 and K+depth 0.9471).

## Table B2. Depth on two other encoders

All 24 cells are RECOMPUTED from `data/tableB2/{kadid,uhdiqa,koniq}.npz`: per-photo predictions of K (block 10), K+depth (blocks 7, 10, 12) and the training-selected best single block (`best_single`) for CLIP-L/14 (`clip`) and DINOv2-L (`dino`), copied from `round21/round21_cell_matched_*.npz`. Photo IDs, labels, splits and resampling groups are those of the Table 1 and Table 2 files, including the restriction to the 900 official UHD-IQA test groups. Seeds 16190 (KADID-10k), 16191 (UHD-IQA) and 9011 (KonIQ-10k).

## Table C1. Cost on one consumer machine

Timings are measurements, not computations. All cells are READ from the stored timing files (`round18a/c5_timing.json`, `round18a/_c5_parts/*.json`, `round18b/round18b_lora.json`), except the storage figure (6,912 bytes = 3 vectors x 1,152 x 2 bytes), which is arithmetic on the stated format and is labelled RECOMPUTED for that reason only. The benchmark timing code is not included. The LoRA row was timed on another host. Descriptive numbers in the scope column (for example 2,015 test rows, batch 32) are not separate cells.

## Table D1. K+depth on KonIQ-10k under alternative split designs

The official-split row is RECOMPUTED (Table 1 file). The other four rows are READ from `round16c/protocol_sensitivity.json` and `round18b/round18b_koniq_lgdm.json`. The interquartile range printed in the fourth row (0.9472 to 0.9497) and the split sizes are not checked. Per-split predictions for the ten-split rows are in the result tree but not copied, because the random splits need labels for all 10,073 photos.

## Table E1. Teacher prior at 50 human labels, held pool (n = 1,524)

All six cells are READ from `round16/round16_r164.json`, `cross_at_50_labels.e4b`. Per-draw predictions of the ten paired label draws were not kept. The held pool's ids (1,524 photos) and MOS are in `data/manifests/koniq_held_pool_table_e1.csv`.

## Table F1. The lookup and the frozen reader on the 40 development references

All nine cells are READ (`round17/round17_r170.json`, `round17/round17_r175.json`, `round19/r191.json`). Nothing in Table F1 is recomputed: the development-reference predictions of the reader were not kept, and the lookup is recomputed only on the held references (Table 6).

## Numbers printed in running text (`--table prose`)

| Where in the paper | Cells | Status | Source |
|---|---|---|---|
| Appendix A, "Other encoders in K+both" | K+depth 0.9478; K+both 0.9483 | RECOMPUTED; READ | Table 1 file, seed 9011; `round15/round15_r153.json` |
| Appendix A, "Trained comparators" | LoRA minus its head alone 0.084 [0.075, 0.094] | RECOMPUTED | Table 1 file, seed 9011 |
| Section 5.3 | three widths recover 0.7% [-5.0%, +6.2%] of the depth gain | READ | `round16/round16_r165v.json`, `capacity_share_M_recovers_of_S_minus_K` |
| Section 6.2 | generic K+depth within 0.0009 of the adapted final layer (attributes) | RECOMPUTED | Table 4 file, seed 16192 |
| Appendix C, "Adapt once" | two interactions; generic K+depth 0.0045 below the adapted final layer (MOS); final layer minus three depths on MOS; depth's lead on the attributes | RECOMPUTED | Table 4 file, seed 16192. The five per-attribute gains are in the regenerated summaries |
| Section 7.2 and Appendix D | 0.888 and 0.968 (K+depth on KADID-10k, reference-disjoint and random-by-image 80 / 20 splits); 0.882 [0.861, 0.904] on the Table 2 splits; 0.795 on UHD-IQA | RECOMPUTED | `data/table5/kadid_temu_ref.npz`, `kadid_temu_img.npz` (per-split SRCC of the per-photo predictions, `round17/round17_p_temu_*_s*.json`, averaged); the Table 2 files |
| Section 7.2 and Appendix D | TeMu-IQA-I printed 0.943 | QUOTED | printed in the cited paper; its split unit is not stated |
| Appendix F, "Further pick rows" | exact best pick, lookup 7 of 41 (17% [7%, 32%]); K+depth 0% [0%, 8.6%] | RECOMPUTED; READ | partition and labels as Table 6; `round18b/round18b_uncertainty.json` |
| Appendix F, "Paired differences", "Depth between and within cells", "Half panels" | lookup minus reader (image-level, between cells); development depth gains; the two half-panel gaps | READ | `round18a/round18a_c2.json`, `round17/round17_r175.json`, `round19/r191.json`, `round19/r191_promoted.json` |

Other numbers in the appendix prose (for example the single-depth control, reference-access and AGIQA-3K results, and the readers fitted on KonIQ-10k and applied elsewhere) are not in the package's checks.

## Cell counts (from `rebuild_tables.py --all`)

| Table | RECOMPUTED | READ | QUOTED |
|---|---|---|---|
| 1 | 13 | 2 | 4 |
| 2 | 10 | 6 | 0 |
| 3 | 6 | 0 | 0 |
| 4 | 12 | 0 | 0 |
| 5 | 8 | 0 | 5 |
| 6 | 3 | 6 | 0 |
| B1 | 0 | 13 | 0 |
| B2 | 24 | 0 | 0 |
| C1 | 1 (arithmetic) | 12 | 0 |
| D1 | 1 | 4 | 0 |
| E1 | 0 | 6 | 0 |
| F1 | 0 | 9 | 0 |
| prose | 14 | 9 | 1 |

The `protocol_2026_12_12` entry in `data/stored_summaries.json` records the recomputed SPAQ and UHD-IQA points and intervals at full precision, including the five Appendix C per-attribute gains.
