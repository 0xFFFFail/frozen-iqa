"""The cells of the paper's tables (revision 9 numbering: Tables 1 to 6, B1, B2, C1, D1, E1, F1) that `rebuild_tables.py --all` checks, with the paper's printed text for each.

Each cell is a dict: table, row, col, paper (the printed text, parsed at its own precision), how, and a recipe.
  how = "recompute": rebuilt from per-image predictions and labels in the supplement (recipe names the data file, the arms and the resample seed).
  how = "read":      a number read from a stored summary in data/stored_summaries.json (not rebuilt; the check only shows that the paper quotes the stored value).
  how = "quoted":    printed in the cited paper, not produced by us; listed so the table is complete, and never checked.
Recompute recipes (kind): "srcc" (SRCC or a paired difference of SRCCs with a percentile interval from group resamples), "split_stat"
(per-split SRCC reduced by mean or median), "lookup" (the no-pixel lookup of Table 6, rebuilt from the labels and the reference partition).
Table "prose" holds numbers the paper prints in running text or bullets and not in a table; its row names the section.
"""

T1, T2, T4, T5 = "table1/koniq_test_predictions.npz", "table2/kadid_ten_splits.npz", "table4/spaq_adaptation_ten_splits.npz", "table5"
UHD, SPAQ = "table2/uhd_test.npz", "table2/spaq_ten_splits.npz"
KD = "pred__K+depth"

CELLS = []


def _add(table, row, col, paper, how, note="", **kw):
    CELLS.append(dict(table=table, row=row, col=col, paper=paper, how=how, note=note, **kw))


def rec(table, row, col, paper, data, expr, seed, note="", ci=True, **kw):
    """expr: list of (coefficient, prediction key[, label key]); the value is the coefficient-weighted sum of the arms' SRCCs (a single arm, or a paired difference)."""
    _add(table, row, col, paper, "recompute", note, recipe=dict(kind="srcc", data=data, expr=expr, seed=seed, ci=ci, **kw))


def rd(table, row, col, paper, key, sign=1, note="", fn=None):
    _add(table, row, col, paper, "read", note, key=key, sign=sign, fn=fn)


def quoted(table, row, col, paper, note="printed in the cited paper; not rerun"):
    _add(table, row, col, paper, "quoted", note)


def diff(a, b, **kw):
    return [(1, a), (-1, b)]


# ===================================================================================================================== Table 1
rd(1, "K, block 11", "SRCC", "0.939 [0.933, 0.945]", "t1.K", note="per-photo K predictions were not kept")
rec(1, "K+depth, blocks 8, 11, 14", "SRCC", "0.948 [0.942, 0.953]", T1, [(1, "pred__kdepth")], 9011)
rd(1, "K+both, K+depth and four other encoders", "SRCC", "0.948 [0.943, 0.953]", "t1.K+both", note="per-photo K+both predictions were not kept")
rec(1, "Linear ridge on the same three-depth features", "SRCC", "0.943 [0.937, 0.948]", T1, [(1, "pred__linear")], 9011)
rec(1, "Linear ridge on the same three-depth features", "K+depth minus this model", "+0.0048 [+0.0030, +0.0066]", T1, diff("pred__kdepth", "pred__linear"), 9011)
rec(1, "MLP head on the same three-depth features", "SRCC", "0.936 [0.929, 0.942]", T1, [(1, "pred__mlp")], 9011)
rec(1, "MLP head on the same three-depth features", "K+depth minus this model", "+0.0114 [+0.0085, +0.0144]", T1, diff("pred__kdepth", "pred__mlp"), 9011)
rec(1, "LoRA, rank 16, first seed", "SRCC", "0.958 [0.953, 0.962]", T1, [(1, "pred__lora_seed1")], 9011)
rec(1, "LoRA, rank 16, first seed", "K+depth minus this model", "-0.0103 [-0.0133, -0.0072]", T1, diff("pred__kdepth", "pred__lora_seed1"), 9011)
rec(1, "LoRA, rank 16, second seed", "SRCC", "0.958 [0.952, 0.962]", T1, [(1, "pred__lora_seed2")], 9011)
rec(1, "LoRA, rank 16, second seed", "K+depth minus this model", "-0.0097 [-0.0130, -0.0063]", T1, diff("pred__kdepth", "pred__lora_seed2"), 9011)
rec(1, "LoRA's head alone, adapters off", "SRCC", "0.874 [0.862, 0.885]", T1, [(1, "pred__head_adapters_off")], 9011)
rec(1, "LoRA's head alone, adapters off", "K+depth minus this model", "+0.0737 [+0.0647, +0.0840]", T1, diff("pred__kdepth", "pred__head_adapters_off"), 9011)
rec(1, "OneAlign [7], 8.2B, released checkpoint, run by us", "SRCC", "0.941 [0.934, 0.947]", T1, [(1, "pred__onealign")], 9011)
rec(1, "OneAlign [7], 8.2B, released checkpoint, run by us", "K+depth minus this model", "+0.0068 [+0.0019, +0.0118]", T1, diff("pred__kdepth", "pred__onealign"), 9011)
quoted(1, "Q-Align [7], printed", "SRCC", "0.940")
quoted(1, "DeQA-Score [8], printed", "SRCC", "0.941")
quoted(1, "TeMu-IQA-S / -I [9], printed", "SRCC, -S", "0.943")
quoted(1, "TeMu-IQA-S / -I [9], printed", "SRCC, -I", "0.946")

# ===================================================================================================================== Table 2
rec(2, "KADID-10k, ten 65 / 16 reference splits, mean", "K", "0.844 [0.820, 0.874]", T2, [(1, "pred__K")], 16190)
rec(2, "KADID-10k, ten 65 / 16 reference splits, mean", "K+depth", "0.882 [0.861, 0.904]", T2, [(1, KD)], 16190)
rec(2, "KADID-10k, ten 65 / 16 reference splits, mean", "Depth gain, K+depth minus K", "+0.038 [+0.024, +0.049]", T2, diff(KD, "pred__K"), 16190)
rd(2, "KADID-10k, ten 65 / 16 reference splits, mean", "K+depth minus K+both", "+0.011 [-0.001, +0.021]", "t2.kadid.depth_minus_both", note="K+both predictions kept for split 0 only")
rec(2, "UHD-IQA, official test (n = 900)", "K", "0.767 [0.733, 0.795]", UHD, [(1, "pred__K")], 16191)
rec(2, "UHD-IQA, official test (n = 900)", "K+depth", "0.795 [0.763, 0.820]", UHD, [(1, KD)], 16191)
rec(2, "UHD-IQA, official test (n = 900)", "Depth gain, K+depth minus K", "+0.028 [+0.015, +0.041]", UHD, diff(KD, "pred__K"), 16191)
rd(2, "UHD-IQA, official test (n = 900)", "K+depth minus K+both", "+0.007 [-0.002, +0.016]", "t2.uhd.depth_minus_both", note="K+both predictions not kept")
rec(2, "SPAQ, ten 80 / 20 splits", "K", "0.926 [0.923, 0.929]", SPAQ, [(1, "pred__K")], 16192)
rec(2, "SPAQ, ten 80 / 20 splits", "K+depth", "0.928 [0.925, 0.931]", SPAQ, [(1, KD)], 16192)
rec(2, "SPAQ, ten 80 / 20 splits", "Depth gain, K+depth minus K", "+0.002 [+0.001, +0.003]", SPAQ, diff(KD, "pred__K"), 16192)
rec(2, "SPAQ, ten 80 / 20 splits", "K+depth minus K+both", "-0.0009 [-0.0016, -0.0002]", SPAQ, diff(KD, "pred__K+both"), 16192)
rd(2, "LIVE Challenge, ten 80 / 20 splits", "K", "0.886 [0.866, 0.900]", "t2.live.K", note="LIVE Challenge predictions were not kept")
rd(2, "LIVE Challenge, ten 80 / 20 splits", "K+depth", "0.900 [0.880, 0.912]", "t2.live.K+depth")
rd(2, "LIVE Challenge, ten 80 / 20 splits", "Depth gain, K+depth minus K", "+0.013 [+0.008, +0.020]", "t2.live.gain")
rd(2, "LIVE Challenge, ten 80 / 20 splits", "K+depth minus K+both", "+0.002 [-0.002, +0.007]", "t2.live.depth_minus_both")

# ===================================================================================================================== Table 3
rec(3, "KADID-10k: best single depth, chosen in training folds", "Its SRCC", "0.839 [0.818, 0.868]", T2, [(1, "pred__best_single")], 16190)
rec(3, "KADID-10k: best single depth, chosen in training folds", "K+depth", "0.882", T2, [(1, KD)], 16190, ci=False)
rec(3, "KADID-10k: best single depth, chosen in training folds", "K+depth minus comparison", "+0.0425 [+0.0274, +0.0527]", T2, diff(KD, "pred__best_single"), 16190)
rec(3, "UHD-IQA: best single depth, chosen in training folds", "Its SRCC", "0.786 [0.755, 0.815]", UHD, [(1, "pred__best_single")], 16191)
rec(3, "UHD-IQA: best single depth, chosen in training folds", "K+depth", "0.795", UHD, [(1, KD)], 16191, ci=False)
rec(3, "UHD-IQA: best single depth, chosen in training folds", "K+depth minus comparison", "+0.0089 [-0.0034, +0.0209]", UHD, diff(KD, "pred__best_single"), 16191)

# ===================================================================================================================== Table 4 (SPAQ adaptation)
_T = ["brightness", "colorfulness", "contrast", "noisiness", "sharpness"]


def arm(cache, form, targets, coef=1.0):
    return [(coef / len(targets), f"pred__{cache}__{form}__{t}", f"y__{t}") for t in targets]


def neg(e):
    return [(-c, *r) for c, *r in e]


def t4(row_form, label, targets, tname, paper_gen, paper_ad, paper_gain):
    g, a = arm("off", row_form, targets), arm("on", row_form, targets)
    rec(4, f"{label}, {tname}", "Generic encoder", paper_gen, T4, g, 16192, ci=False)
    rec(4, f"{label}, {tname}", "Adapted encoder", paper_ad, T4, a, 16192, ci=False)
    rec(4, f"{label}, {tname}", "Adaptation gain", paper_gain, T4, a + neg(g), 16192)


t4("final", "Final layer", _T, "five attributes", "0.8270", "0.8602", "+0.0332 [+0.0305, +0.0361]")
t4("Kpdepth", "Three depths (K+depth)", _T, "five attributes", "0.8593", "0.8633", "+0.0041 [+0.0032, +0.0049]")
t4("final", "Final layer", ["mos"], "MOS", "0.9100", "0.9326", "+0.0226 [+0.0204, +0.0249]")
t4("Kpdepth", "Three depths (K+depth)", ["mos"], "MOS", "0.9281", "0.9327", "+0.0046 [+0.0036, +0.0056]")

# ===================================================================================================================== Table 5 (KADID-10k beside published scores)
_k = lambda row, red: dict(kind="split_stat", data=f"{T5}/kadid_{row}.npz", reducer=red)
_QA, _LO, _ND = "Q-Align's released split: one split of 16 test references", "Ten 65 / 16 reference splits from LoDa's split generator; median", "Ten reference-disjoint 70 / 10 / 20 splits, drawn by us; median"
rec(5, _QA, "K+depth", "0.869 [0.837, 0.906]", f"{T5}/kadid_qalign.npz", [(1, KD)], 20190)
quoted(5, _QA, "Printed, Q-Align [7]", "0.919")
_add(5, _QA, "Difference", "-0.050", "recompute", "recomputed K+depth minus the printed 0.919", recipe=dict(kind="split_stat", data=f"{T5}/kadid_qalign.npz", reducer="mean", minus=0.919))
_add(5, _LO, "K+depth", "0.895", "recompute", recipe=_k("loda", "median"))
quoted(5, _LO, "Printed, LoDa [17]", "0.931")
_add(5, _LO, "Difference", "-0.036", "recompute", "recomputed K+depth minus the printed 0.931", recipe=dict(_k("loda", "median"), minus=0.931))
_add(5, _ND, "K+depth", "0.859", "recompute", recipe=_k("ref701020val", "median"))
for nm, cite, v, d in (("ARNIQA", "[16]", 0.908, "-0.049"), ("CONTRIQUE", "[15]", 0.934, "-0.075"), ("LGDM", "[12]", 0.958, "-0.099")):
    quoted(5, _ND, f"Printed, {nm} {cite}", f"{v:.3f}")
    _add(5, _ND, f"Difference to {nm}", d, "recompute", f"recomputed K+depth minus the printed {v}", recipe=dict(_k("ref701020val", "median"), minus=v))

# ===================================================================================================================== Table 6 (lookup, held references)
_L = lambda what: dict(kind="lookup", what=what, seed=18290)
_add(6, "Image-level SRCC", "Lookup", "0.940 [0.933, 0.948]", "recompute", recipe=_L("image"))
rd(6, "Image-level SRCC", "K+depth", "0.857 [0.824, 0.889]", "t6.held.image_kd", note="held-reference reader predictions were not kept")
_add(6, "Pick regret", "Lookup", "0.16 [0.12, 0.20]", "recompute", recipe=_L("regret"))
rd(6, "Pick regret", "K+depth", "0.33 [0.27, 0.41]", "t6.held.regret_kd")
_add(6, "SRCC between cells", "Lookup", "0.996", "recompute", recipe=_L("between"))
rd(6, "SRCC between cells", "K+depth", "0.982", "t6.held.between_kd")
rd(6, "SRCC within a cell", "K+depth", "0.30 [0.18, 0.40]", "t6.held.within_kd", note="the lookup's within-cell SRCC is undefined (constant), so the table prints no number for it")
rd(6, "Within a cell, against a half panel of raters", "Lookup column: raters", "0.60 [0.55, 0.62]", "t6.panel.held.raters", note="the half-panel manifest includes the ratings; this cell reads a stored summary")
rd(6, "Within a cell, against a half panel of raters", "K+depth", "0.27 [0.16, 0.36]", "t6.panel.held.reader")

# ===================================================================================================================== Table B1 (KonIQ-10k out of fold)
_b = "KonIQ-10k: "
rd("B1", _b + "block 11, one width (K)", "Its SRCC", "0.936", "b1.own__K", note="out-of-fold predictions were not kept")
rd("B1", _b + "block 11, one width (K)", "K+depth", "0.948", "b1.own__S", note="out-of-fold K+depth, as stored")
rd("B1", _b + "block 11, one width (K)", "K+depth minus comparison", "+0.0115 [+0.0100, +0.0131]", "b1.S_minus_K")
rd("B1", _b + "block 11 at three widths", "Its SRCC", "0.936", "b1.own__M")
rd("B1", _b + "block 11 at three widths", "K+depth", "0.948", "b1.own__S")
rd("B1", _b + "block 11 at three widths", "K+depth minus comparison", "+0.0114 [+0.0099, +0.0130]", "b1.S_minus_M.own")
rd("B1", _b + "block 11 at three widths", "At matched effective degrees of freedom", "+0.0121 [+0.0105, +0.0138]", "b1.S_minus_M.matched")
rd("B1", _b + "blocks 8, 11, 14, one kernel on the concatenation", "Its SRCC", "0.947", "b1.own__C")
rd("B1", _b + "blocks 8, 11, 14, one kernel on the concatenation", "K+depth", "0.948", "b1.own__S")
rd("B1", _b + "blocks 8, 11, 14, one kernel on the concatenation", "K+depth minus comparison", "+0.0002 [+0.0000, +0.0004]", "b1.C_minus_S", sign=-1, note="stored as comparison minus K+depth; sign reversed")
rd("B1", _b + "blocks 8, 11, 14, mean of three per-block readers", "Its SRCC", "0.945", "b1.own__A")
rd("B1", _b + "blocks 8, 11, 14, mean of three per-block readers", "K+depth", "0.948", "b1.own__S")
rd("B1", _b + "blocks 8, 11, 14, mean of three per-block readers", "K+depth minus comparison", "+0.0023 [+0.0014, +0.0032]", "b1.A_minus_S", sign=-1, note="stored as comparison minus K+depth; sign reversed")

# ===================================================================================================================== Table B2 (two other encoders)
rec("B2", "CLIP-L/14, KADID-10k", "K", "0.853", "tableB2/kadid.npz", [(1, "pred__clip__K")], 16190, ci=False)
rec("B2", "CLIP-L/14, KADID-10k", "K+depth", "0.883", "tableB2/kadid.npz", [(1, "pred__clip__K+depth")], 16190, ci=False)
rec("B2", "CLIP-L/14, KADID-10k", "K+depth minus K", "+0.030 [+0.019, +0.038]", "tableB2/kadid.npz", diff("pred__clip__K+depth", "pred__clip__K"), 16190)
rec("B2", "CLIP-L/14, KADID-10k", "K+depth minus best single", "-0.005 [-0.019, +0.011]", "tableB2/kadid.npz", diff("pred__clip__K+depth", "pred__clip__best_single"), 16190)
rec("B2", "CLIP-L/14, UHD-IQA", "K", "0.716", "tableB2/uhdiqa.npz", [(1, "pred__clip__K")], 16191, ci=False)
rec("B2", "CLIP-L/14, UHD-IQA", "K+depth", "0.744", "tableB2/uhdiqa.npz", [(1, "pred__clip__K+depth")], 16191, ci=False)
rec("B2", "CLIP-L/14, UHD-IQA", "K+depth minus K", "+0.028 [+0.014, +0.041]", "tableB2/uhdiqa.npz", diff("pred__clip__K+depth", "pred__clip__K"), 16191)
rec("B2", "CLIP-L/14, UHD-IQA", "K+depth minus best single", "+0.028 [+0.014, +0.041]", "tableB2/uhdiqa.npz", diff("pred__clip__K+depth", "pred__clip__best_single"), 16191)
rec("B2", "DINOv2-L, KADID-10k", "K", "0.803", "tableB2/kadid.npz", [(1, "pred__dino__K")], 16190, ci=False)
rec("B2", "DINOv2-L, KADID-10k", "K+depth", "0.814", "tableB2/kadid.npz", [(1, "pred__dino__K+depth")], 16190, ci=False)
rec("B2", "DINOv2-L, KADID-10k", "K+depth minus K", "+0.011 [-0.001, +0.024]", "tableB2/kadid.npz", diff("pred__dino__K+depth", "pred__dino__K"), 16190)
rec("B2", "DINOv2-L, KADID-10k", "K+depth minus best single", "+0.010 [-0.003, +0.022]", "tableB2/kadid.npz", diff("pred__dino__K+depth", "pred__dino__best_single"), 16190)
rec("B2", "DINOv2-L, UHD-IQA", "K", "0.664", "tableB2/uhdiqa.npz", [(1, "pred__dino__K")], 16191, ci=False)
rec("B2", "DINOv2-L, UHD-IQA", "K+depth", "0.683", "tableB2/uhdiqa.npz", [(1, "pred__dino__K+depth")], 16191, ci=False)
rec("B2", "DINOv2-L, UHD-IQA", "K+depth minus K", "+0.019 [+0.006, +0.032]", "tableB2/uhdiqa.npz", diff("pred__dino__K+depth", "pred__dino__K"), 16191)
rec("B2", "DINOv2-L, UHD-IQA", "K+depth minus best single", "+0.009 [-0.001, +0.019]", "tableB2/uhdiqa.npz", diff("pred__dino__K+depth", "pred__dino__best_single"), 16191)
rec("B2", "CLIP-L/14, KonIQ-10k", "K", "0.919", "tableB2/koniq.npz", [(1, "pred__clip__K")], 9011, ci=False)
rec("B2", "CLIP-L/14, KonIQ-10k", "K+depth", "0.931", "tableB2/koniq.npz", [(1, "pred__clip__K+depth")], 9011, ci=False)
rec("B2", "CLIP-L/14, KonIQ-10k", "K+depth minus K", "+0.013 [+0.009, +0.016]", "tableB2/koniq.npz", diff("pred__clip__K+depth", "pred__clip__K"), 9011)
rec("B2", "CLIP-L/14, KonIQ-10k", "K+depth minus best single", "+0.015 [+0.011, +0.019]", "tableB2/koniq.npz", diff("pred__clip__K+depth", "pred__clip__best_single"), 9011)
rec("B2", "DINOv2-L, KonIQ-10k", "K", "0.897", "tableB2/koniq.npz", [(1, "pred__dino__K")], 9011, ci=False)
rec("B2", "DINOv2-L, KonIQ-10k", "K+depth", "0.914", "tableB2/koniq.npz", [(1, "pred__dino__K+depth")], 9011, ci=False)
rec("B2", "DINOv2-L, KonIQ-10k", "K+depth minus K", "+0.017 [+0.013, +0.022]", "tableB2/koniq.npz", diff("pred__dino__K+depth", "pred__dino__K"), 9011)
rec("B2", "DINOv2-L, KonIQ-10k", "K+depth minus best single", "+0.003 [+0.000, +0.006]", "tableB2/koniq.npz", diff("pred__dino__K+depth", "pred__dino__best_single"), 9011)

# ===================================================================================================================== Table C1 (timings are stored measurements)
rd("C1", "Feature extraction, GPU", "images per second", "29.7", "c1.images_per_second")
rd("C1", "Feature extraction, GPU", "seconds for 500 images", "16.8", "c1.wall_s")
rd("C1", "Feature extraction, GPU", "images timed", "500", "c1.n_timed")
rd("C1", "Feature build for KonIQ-10k (10,073 images)", "minutes", "5.6", "c1.build_minutes")
_add("C1", "Stored features", "bytes per image", "6,912", "recompute", "arithmetic on the stated format: three vectors of 1,152 float16 numbers", recipe=dict(kind="arith", value=3 * 1152 * 2))
rd("C1", "Refit on cached features, fixed settings", "seconds, 4 CPU threads", "12.9", "c1.refit_fixed_t4_s")
rd("C1", "Refit with settings selection", "minutes, 4 CPU threads", "2.3", "c1.refit_select_t4_s", fn="div60")
rd("C1", "Scoring one new image, end to end", "GPU ms at batch 1", "44", "c1.serve_gpu_b1_ms")
rd("C1", "Scoring one new image, end to end", "GPU ms per image at batch 32", "37", "c1.serve_gpu_b32_ms")
rd("C1", "Scoring one new image, end to end", "CPU seconds at batch 1", "1.37", "c1.serve_cpu_b1_ms", fn="div1000")
rd("C1", "Scoring one new image, end to end", "CPU requests timed", "5", "c1.serve_cpu_requests")
rd("C1", "LoRA rank 16", "minutes, final fit", "15.0", "c1.lora_final_min", note="A100, another host")
rd("C1", "LoRA rank 16", "minutes, all three fits, training and evaluation", "34.2", "c1.lora_train_eval_min", note="A100, another host")

# ===================================================================================================================== Table D1
rec("D1", "Official split (Table 1)", "K+depth SRCC", "0.9478", T1, [(1, "pred__kdepth")], 9011, ci=False)
rd("D1", "Q-Align's released lists, one fit", "K+depth SRCC", "0.9476", "d1.qalign_lists")
rd("D1", "Ten random 80 / 20 splits of all 10,073 photos, mean", "K+depth SRCC", "0.9486", "d1.random80")
rd("D1", "Ten random 70 / 10 / 20 splits of all 10,073 photos, median", "K+depth SRCC", "0.9489", "d1.lgdm_full.median", note="per-split predictions are stored in the result tree but not copied here (labels for all 10,073 photos needed)")
rd("D1", "Ten random 70 / 10 / 20 splits of the 9,061 fit and test photos, with duplicate removal, median", "K+depth SRCC", "0.9484", "d1.lgdm_dedup")

# ===================================================================================================================== Table E1 (per-draw predictions were not kept)
rd("E1", "K", "Labels only", "0.782 [0.757, 0.804]", "e1.K.labels")
rd("E1", "K", "With the prior", "0.855 [0.838, 0.870]", "e1.K.prior")
rd("E1", "K", "Paired gain", "+0.073 [+0.053, +0.094]", "e1.K.gain")
rd("E1", "K+depth", "Labels only", "0.793 [0.771, 0.813]", "e1.KD.labels")
rd("E1", "K+depth", "With the prior", "0.866 [0.851, 0.880]", "e1.KD.prior")
rd("E1", "K+depth", "Paired gain", "+0.073 [+0.056, +0.093]", "e1.KD.gain")

# ===================================================================================================================== Table F1 (lookup, development references; all stored)
rd("F1", "Image-level SRCC", "Lookup", "0.941 [0.935, 0.948]", "f1.dev.image_lookup")
rd("F1", "Image-level SRCC", "K+depth", "0.871 [0.852, 0.911]", "f1.dev.image_kd")
rd("F1", "Pick regret", "Lookup", "0.18 [0.14, 0.22]", "f1.dev.regret_lookup")
rd("F1", "Pick regret", "K+depth", "0.34 [0.27, 0.41]", "f1.dev.regret_kd")
rd("F1", "SRCC between cells", "Lookup", "0.991", "f1.dev.between_lookup")
rd("F1", "SRCC between cells", "K+depth", "0.979", "f1.dev.between_kd")
rd("F1", "SRCC within a cell", "K+depth", "0.23 [0.11, 0.31]", "f1.dev.within_kd", note="the lookup's within-cell SRCC is undefined, so the table prints no number for it")
rd("F1", "Within a cell, against a half panel of raters", "Lookup column: raters", "0.57 [0.50, 0.59]", "f1.panel.dev.raters")
rd("F1", "Within a cell, against a half panel of raters", "K+depth", "0.20 [0.09, 0.28]", "f1.panel.dev.reader")

# ===================================================================================================================== prose: numbers printed in running text or bullets, not in a table
P = "prose"
rec(P, "Appendix A, Other encoders in K+both", "K+depth on the KonIQ-10k test split, four decimals", "0.9478", T1, [(1, "pred__kdepth")], 9011, ci=False)
rd(P, "Appendix A, Other encoders in K+both", "K+both on the KonIQ-10k test split, four decimals", "0.9483", "t1.K+both")
rec(P, "Appendix A, Trained comparators", "LoRA minus its head alone", "0.084 [0.075, 0.094]", T1, diff("pred__lora_seed1", "pred__head_adapters_off"), 9011)
rd(P, "Section 5.3", "share of the depth gain recovered by three widths, %", "0.7% [-5.0%, +6.2%]", "b1.capacity_share", fn="pct")
rec(P, "Section 6.2", "adapted final layer minus generic K+depth, attributes", "0.0009", T4, arm("on", "final", _T) + neg(arm("off", "Kpdepth", _T)), 16192, ci=False)
rec(P, "Appendix C, Adapt once", "interaction of readout and adaptation, attributes", "+0.0291 [+0.0266, +0.0319]", T4,
    arm("on", "final", _T) + neg(arm("off", "final", _T)) + neg(arm("on", "Kpdepth", _T)) + arm("off", "Kpdepth", _T), 16192)
rec(P, "Appendix C, Adapt once", "interaction of readout and adaptation, MOS", "+0.0179 [+0.0158, +0.0203]", T4,
    arm("on", "final", ["mos"]) + neg(arm("off", "final", ["mos"])) + neg(arm("on", "Kpdepth", ["mos"])) + arm("off", "Kpdepth", ["mos"]), 16192)
rec(P, "Appendix C, Adapt once", "adapted final layer minus generic K+depth, MOS", "0.0045", T4, arm("on", "final", ["mos"]) + neg(arm("off", "Kpdepth", ["mos"])), 16192, ci=False)
rec(P, "Appendix C, Adapt once", "adapted final layer minus adapted K+depth, MOS", "-0.0001 [-0.0012, +0.0010]", T4, arm("on", "final", ["mos"]) + neg(arm("on", "Kpdepth", ["mos"])), 16192)
rec(P, "Appendix C, Adapt once", "adapted K+depth minus adapted final layer, attributes", "0.0031 [0.0016, 0.0046]", T4, arm("on", "Kpdepth", _T) + neg(arm("on", "final", _T)), 16192)
_add(P, "Section 7.2 and Appendix D, KADID-10k protocols", "K+depth, ten reference-disjoint 80 / 20 splits, mean", "0.888", "recompute", recipe=_k("temu_ref", "mean"))
_add(P, "Section 7.2 and Appendix D, KADID-10k protocols", "K+depth, ten random 80 / 20 splits by image, mean", "0.968", "recompute", recipe=_k("temu_img", "mean"))
quoted(P, "Section 7.2 and Appendix D, KADID-10k protocols", "TeMu-IQA-I [9], printed, random 80 / 20 splits", "0.943")
rec(P, "Appendix D, KADID-10k protocols", "K+depth on the ten 65 / 16 splits of Table 2", "0.882 [0.861, 0.904]", T2, [(1, KD)], 16190)
rec(P, "Section 7.2", "K+depth, UHD-IQA official test", "0.795", UHD, [(1, KD)], 16191, ci=False)
_add(P, "Appendix F, Further pick rows (held references)", "exact best pick, lookup (count of 41)", "7", "recompute", recipe=_L("exact_count"))
_add(P, "Appendix F, Further pick rows (held references)", "exact best pick, lookup (share, Clopper-Pearson)", "17% [7%, 32%]", "recompute", recipe=_L("exact_share"))
rd(P, "Appendix F, Further pick rows (held references)", "exact best pick, K+depth (share, Clopper-Pearson)", "0% [0%, 8.6%]", "t6.held.exact_kd_cp", fn="cp_zero")
rd(P, "Appendix F, Paired differences, held references", "lookup minus reader, image-level", "0.0835 [0.050, 0.115]", "t6.held.lookup_minus_kd_image")
rd(P, "Appendix F, Paired differences, held references", "lookup minus reader, between cells", "+0.014 [+0.011, +0.018]", "t6.held.lookup_minus_kd_between")
rd(P, "Appendix F, Depth between and within cells (development)", "depth gain between cells", "+0.0075 [+0.005, +0.010]", "f1.dev.between_depth_gain")
rd(P, "Appendix F, Depth between and within cells (development)", "depth gain within a cell", "+0.040 [-0.022, +0.100]", "f1.dev.within_depth_gain")
rd(P, "Appendix F, Half panels", "raters minus reader, held references", "0.330 [0.234, 0.426]", "t6.panel.held.gap")
rd(P, "Appendix F, Half panels", "raters minus reader, development references", "0.366 [0.255, 0.470]", "f1.panel.dev.gap")
