"""KonIQ-10k with the official split: extract -> fit on the training images -> score -> SRCC on the official test images.

    python examples/koniq_quickstart.py --images PATH/TO/1024x768 --csv PATH/TO/koniq10k_distributions_sets.csv [--subset 1000]

You download KonIQ-10k yourself (see koniq_quickstart.md); nothing is bundled.
--feats reuses a feature file from an earlier run, skipping extraction.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

import frozen_iqa
from frozen_iqa import evaluate
from frozen_iqa.features import align


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="folder with the KonIQ-10k 1024x768 jpgs")
    ap.add_argument("--csv", required=True, help="koniq10k_distributions_sets.csv (image_name, MOS, set)")
    ap.add_argument("--subset", type=int, default=0, help="use a seeded random subset of this many images (fast path; 1000 runs on a laptop CPU)")
    ap.add_argument("--workdir", default="quickstart_out")
    ap.add_argument("--feats", help="reuse this feature file instead of extracting")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--model-path", default=None, help="a local copy of the encoder (default: download the pinned revision)")
    a = ap.parse_args()

    work = Path(a.workdir)
    work.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8-sig")))
    if a.subset:
        keep = np.random.default_rng(0).permutation(len(rows))[:a.subset]
        rows = [rows[i] for i in sorted(keep)]
    with open(work / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "score", "set"])
        w.writerows((r["image_name"], r["MOS"], r["set"]) for r in rows)
    sets = {s: sum(r["set"] == s for r in rows) for s in ("training", "validation", "test")}
    print(f"{len(rows)} images: {sets} (the validation images are not needed: the reader tunes itself by inner CV on the training images)")

    feats = Path(a.feats) if a.feats else work / "features.npz"
    t0 = time.perf_counter()
    if not a.feats:
        listing = work / "images.txt"
        listing.write_text("\n".join(str((Path(a.images) / r["image_name"]).resolve()) for r in rows), encoding="utf-8")
        frozen_iqa.extract(listing, feats, device=a.device, model_path=a.model_path)
    t_extract = time.perf_counter() - t0

    train = [r for r in rows if r["set"] == "training"]
    test = [r for r in rows if r["set"] == "test"]
    with np.load(feats, allow_pickle=False) as archive:
        test_rows = align(archive["ids"], [r["image_name"] for r in train + test])[len(train):]

    t0 = time.perf_counter()
    frozen_iqa.fit(feats, work / "labels.csv", work / "model.npz", score_col="score", where="set=training")
    t_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    _, scores = frozen_iqa.score(work / "model.npz", feats, work / "scores.csv")
    t_score = time.perf_counter() - t0

    pred = scores[test_rows]
    y = np.array([float(r["MOS"]) for r in test])
    np.savez(work / "test_predictions.npz", pred=pred, y=y)          # for scripts/rebuild_tables.py
    print(f"official test split, {len(test)} images: SRCC {evaluate.srcc(pred, y):.4f}  PLCC {evaluate.plcc(pred, y):.4f}")
    print(f"timings: extraction {t_extract:.1f} s, fit (inner CV + final) {t_fit:.1f} s, scoring {t_score:.1f} s")


if __name__ == "__main__":
    main()
