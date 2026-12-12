"""Recompute numbers from saved prediction files and compare them with the numbers on record, or with the paper's printed tables.

Mode 1, a manifest of rows (the original use):
    python scripts/rebuild_tables.py scripts/tables_manifest.example.json
The manifest is a json list; each entry names a row of a results table:
    {"name": "KonIQ-10k test, K+depth",
     "predictions": "preds.npz", "pred_key": "pred",      # npz array, or a csv column
     "labels": "preds.npz",      "label_key": "y",
     "expected_srcc": 0.9478172255515342, "tol": 1e-9}    # expected_* and tol are optional
Paths are relative to the manifest. Prediction and label rows must be in the same order. Exit status 1 if any number misses its tolerance.

Mode 2, the paper's Tables 1 to 6, B1, B2, C1, D1, E1 and F1, and selected prose (group "prose"):
    python scripts/rebuild_tables.py --all [--supplement ../supplement] [--table 4] [--boot 2000]      # --table: 1 to 6, B1, B2, C1, D1, E1, F1 or prose
Reads the per-image predictions, labels and stored summaries and prints each expected value (from scripts/table_cells.py,
including the revised SPAQ and UHD-IQA results) beside the value found, with a status:
    RECOMPUTED  rebuilt here from per-image predictions and labels (SRCC, paired differences, and percentile intervals from the
                seeded group resamples of the paper's evaluation section);
    READ        taken from a stored summary (a number computed when the result was produced; the per-image predictions behind it
                were not kept). It shows that the paper quotes the stored value; it does not reproduce it;
    QUOTED      printed in the cited paper, not produced by us, never checked.
Exit status 1 if any RECOMPUTED or READ cell differs at the printed precision.
"""
import argparse
import csv
import json
import math
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from frozen_iqa import evaluate as ev           # noqa: E402
from frozen_iqa.evaluate import plcc, srcc      # noqa: E402


def load_column(path, key):
    path = Path(path)
    if path.suffix == ".npz":
        return np.asarray(np.load(path, allow_pickle=False)[key], float)
    with open(path, newline="", encoding="utf-8-sig") as f:
        return np.array([float(r[key]) for r in csv.DictReader(f)])


# ================================================================================================================ mode 1: manifest

def run_manifest(manifest):
    manifest = Path(manifest)
    ok = True
    print(f"{'row':45s} {'n':>6s} {'SRCC':>12s} {'PLCC':>9s}  check")
    for e in json.loads(manifest.read_text(encoding="utf-8")):
        base = manifest.parent
        p = load_column(base / e["predictions"], e.get("pred_key", "pred"))
        y = load_column(base / e["labels"], e.get("label_key", "y"))
        s, c = srcc(p, y), plcc(p, y)
        verdict = ""
        for stat, got in (("srcc", s), ("plcc", c)):
            want = e.get(f"expected_{stat}")
            if want is not None:
                d = abs(got - want)
                good = d <= e.get("tol", 1e-9)
                ok &= good
                verdict += f"{stat} {'ok' if good else 'MISS'} (stored {want:.10f}, diff {d:.1e}) "
        print(f"{e['name']:45s} {len(y):6d} {s:12.10f} {c:9.6f}  {verdict}")
    return 0 if ok else 1


# ================================================================================================================ mode 2: the paper's tables

class Store:
    """Loads the supplement's files once and caches resample weights, label ranks and per-arm resample draws."""

    def __init__(self, root, boot):
        self.root, self.boot = Path(root), boot
        self._npz, self._W, self._yr, self._draws, self._splits = {}, {}, {}, {}, {}

    def npz(self, rel):
        if rel not in self._npz:
            p = self.root / "data" / rel
            with np.load(p, allow_pickle=False) as archive:
                self._npz[rel] = dict(archive.items())
        return self._npz[rel]

    def weights(self, rel, seed):
        """One weight per group of the data file's group universe, [1 + boot, n_universe]; rows of a split are picked by group."""
        key = (rel, seed)
        if key not in self._W:
            z = self.npz(rel)
            if rel in ("table2/uhd_test.npz", "tableB2/uhdiqa.npz"):
                u = np.unique(z["group"])
            else:
                u = np.unique(z.get("universe", z["group"]))
            self._W[key] = (u, ev.group_weights(np.arange(len(u)), self.boot, seed))
        return self._W[key]

    def split_rows(self, rel):
        if rel not in self._splits:
            z = self.npz(rel)
            split = z.get("split", np.zeros(len(z["group"]), int))
            selected = {}
            for s in np.unique(split):
                rows = np.flatnonzero(split == s)
                if rel in ("table2/spaq_ten_splits.npz", "table4/spaq_adaptation_ten_splits.npz"):
                    by_id = rows[np.argsort(z["ids"][rows], kind="stable")]
                    first = np.unique(z["group"][by_id], return_index=True)[1]
                    rows = np.sort(by_id[first])
                selected[s] = rows
            self._splits[rel] = selected
        return self._splits[rel]

    def draws(self, rel, seed, pred, ykey):
        """[1 + boot] SRCC draws of one arm: the weighted SRCC in each split, averaged over splits (row 0 is the point)."""
        key = (rel, seed, pred, ykey)
        if key not in self._draws:
            z = self.npz(rel)
            u, Wg = self.weights(rel, seed)
            out = []
            for s, rows in self.split_rows(rel).items():
                groups = z["group"][rows]
                cols = np.searchsorted(u, groups)
                if np.any(cols == len(u)) or not np.array_equal(u[cols], groups):
                    raise ValueError(f"{rel} has evaluation groups outside its resampling universe")
                W = Wg[:, cols]
                p, y = ev._ranking_inputs(z[pred][rows], z[ykey][rows], ndim=1)
                yk = (rel, seed, int(s), ykey)
                if yk not in self._yr:
                    self._yr[yk] = ev._wrank(y, W)
                out.append(ev._wcorr(ev._wrank(p, W), self._yr[yk], W))
            self._draws[key] = np.mean(out, axis=0)
        return self._draws[key]


def recompute_srcc(S, r):
    d = 0.0
    for c, pred, *y in r["expr"]:
        d = d + c * S.draws(r["data"], r["seed"], pred, y[0] if y else "y")
    s = ev.summary(d)
    return [s["point"]] + (s["ci95"] if r.get("ci", True) else [])


def recompute_split_stat(S, r):
    from scipy.stats import spearmanr
    z = S.npz(r["data"])
    v = [spearmanr(z["pred__K+depth"][z["split"] == s], z["y"][z["split"] == s])[0] for s in np.unique(z["split"])]
    val = float(np.median(v) if r["reducer"] == "median" else np.mean(v))
    return [val - r.get("minus", 0.0)]


def read_labels(root):
    with open(Path(root) / "data" / "common" / "kadid_labels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return (np.array([r["ref"] for r in rows]), np.array([float(r["mos"]) for r in rows]),
            (np.array([int(r["type"]) for r in rows]) - 1) * 5 + np.array([int(r["level"]) for r in rows]) - 1)


def recompute_lookup(S, r):
    """Table 6's no-pixel lookup: the mean score per damage type x level over the 40 development references, applied to the 41 held references."""
    if "lookup" not in S._npz:
        part = json.loads((S.root / "data" / "table6" / "partition.json").read_text())
        ref, mos, pos = read_labels(S.root)
        dev, held = np.isin(ref, part["development_references"]), np.isin(ref, part["held_references"])
        table = np.bincount(pos[dev], weights=mos[dev], minlength=125) / np.bincount(pos[dev], minlength=125)
        names = sorted(part["held_references"])
        grid = np.full((len(names), 125), np.nan)
        for i, n in enumerate(names):
            m = ref == n
            grid[i, pos[m]] = mos[m]
        S._npz["lookup"] = dict(table=table, held=held, ref=ref, mos=mos, pos=pos, names=names, grid=grid)
    L, what = S._npz["lookup"], r["what"]
    u = np.array(L["names"])
    Wg = ev.group_weights(np.arange(len(u)), S.boot, r["seed"])
    if what == "image":
        g = L["ref"][L["held"]]
        s = ev.summary(ev.weighted_srcc(L["table"][L["pos"][L["held"]]], L["mos"][L["held"]], Wg[:, np.searchsorted(u, g)]))
        return [s["point"]] + s["ci95"]
    if what == "between":
        from scipy.stats import spearmanr
        return [float(spearmanr(L["table"], L["grid"].mean(0))[0])]
    pick = int(np.argmax(L["table"]))
    if what == "regret":
        reg = L["grid"].max(1) - L["grid"][:, pick]
        s = ev.summary((Wg * reg).sum(1) / Wg.sum(1))
        return [s["point"]] + s["ci95"]
    k, n = int((L["grid"][:, pick] == L["grid"].max(1)).sum()), len(u)
    if what == "exact_count":
        return [k]
    from scipy.stats import beta
    lo, hi = (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))
    return [100.0 * k / n, 100.0 * lo, 100.0 * hi]


def recompute(S, cell):
    r = cell["recipe"]
    return {"srcc": recompute_srcc, "split_stat": recompute_split_stat, "lookup": recompute_lookup,
            "arith": lambda S, r: [float(r["value"])]}[r["kind"]](S, r)


def read_value(summaries, cell):
    v = summaries[cell["key"]]["value"]
    vals = [v["point"]] + (list(v["ci95"]) if v.get("ci95") else []) if isinstance(v, dict) else [v]
    if isinstance(v, list):
        vals = list(v)
    fn = cell.get("fn")
    if fn == "pct":
        vals = [100 * x for x in vals]
    elif fn == "div60":
        vals = [x / 60 for x in vals]
    elif fn == "div1000":
        vals = [x / 1000 for x in vals]
    elif fn == "cp_zero":
        vals = [0.0] + [100 * x for x in vals]            # the stored value is the Clopper-Pearson interval of "0 of 41"
    if cell.get("sign", 1) == -1:
        vals = [-vals[0]] + [-x for x in reversed(vals[1:])]
    return vals


NUM = re.compile(r"[+-]?\d[\d,]*\.?\d*%?")


def parse_paper(text):
    """'+0.0068 [+0.0019, +0.0118]' -> [(0.0068, 4, False, True), ...]: the value, its decimals, whether it is a percentage and whether it carries a plus sign."""
    out = []
    for tok in NUM.findall(text):
        pct = tok.endswith("%")
        t = tok.rstrip("%").replace(",", "")
        out.append((float(t), len(t.split(".")[1]) if "." in t else 0, pct, tok.startswith("+")))
    return out


def matches(found, printed):
    """Round the found value to the printed decimals (half up) and compare."""
    q = Decimal(1).scaleb(-printed[1])
    return float(Decimal(repr(float(found))).quantize(q, rounding=ROUND_HALF_UP)) == printed[0]


def fmt(vals, printed):
    parts = [f"{'+' if p[3] and v >= 0 else ''}{v:.{p[1]}f}{'%' if p[2] else ''}" for v, p in zip(vals, printed)]
    return parts[0] + (f" [{parts[1]}, {parts[2]}]" if len(parts) == 3 else "")


def run_all(root, only, boot):
    from table_cells import CELLS
    S = Store(root, boot)
    summaries = json.loads((Path(root) / "data" / "stored_summaries.json").read_text())
    tally, bad = {}, []
    print(f"{'table':5s} {'row / column':78s} {'expected':>30s}  {'found':>30s}  status")
    for c in CELLS:
        if only and str(c["table"]) != str(only):
            continue
        label = f"{c['row']} / {c['col']}"[:78]
        status = {"recompute": "RECOMPUTED", "read": "READ", "quoted": "QUOTED"}[c["how"]]
        if c["how"] == "quoted":
            print(f"{c['table']!s:5s} {label:78s} {c['paper']:>30s}  {'(not rerun)':>30s}  {status}")
            tally.setdefault(c["table"], {}).setdefault(status, [0, 0])[0] += 1
            continue
        printed = parse_paper(c["paper"])
        vals = recompute(S, c) if c["how"] == "recompute" else read_value(summaries, c)
        found = list(vals)
        ok = len(found) >= len(printed) and all(matches(f, p) for f, p in zip(found, printed))
        tally.setdefault(c["table"], {}).setdefault(status, [0, 0])
        tally[c["table"]][status][0] += 1
        tally[c["table"]][status][1] += (0 if ok else 1)
        if not ok:
            bad.append((c, found))
        print(f"{c['table']!s:5s} {label:78s} {c['paper']:>30s}  {fmt(found, printed) if len(found) >= len(printed) else str(found):>30s}  {status}{'' if ok else '  MISMATCH'}")
    print("\nsummary (cells checked / mismatches):")
    for t, d in tally.items():
        print(f"  {'Prose' if t == 'prose' else 'Table ' + str(t)}: " + "; ".join(f"{k} {n}" + (f" ({m} MISMATCH)" if m else "") for k, (n, m) in d.items()))
    for c, found in bad:
        print(f"MISMATCH {'Table ' if c['table'] != 'prose' else ''}{c['table']} {c['row']} / {c['col']}: expected {c['paper']}, found {found}")
    return 1 if bad else 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", nargs="?")
    ap.add_argument("--all", action="store_true", help="check the registered table cells and selected prose against the supplement")
    ap.add_argument("--supplement", default=str(HERE.parents[1] / "supplement"))
    ap.add_argument("--table", help="only this table (1 to 6, B1, B2, C1, D1, E1, F1) or the text numbers (prose)")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv[1:])
    if a.all:
        return run_all(a.supplement, a.table, a.boot)
    if a.manifest:
        return run_manifest(a.manifest)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
