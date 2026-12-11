"""Feature files (npz) and label files (csv): reading, writing and aligning rows by image id."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from . import config


def atomic_savez(path, **arrays):
    """Write an npz next to its final name, then rename: an interrupted write never leaves a half file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def feature_meta():
    return {"model_id": config.MODEL_ID, "revision": config.REVISION, "blocks": list(config.BLOCKS), "max_patches": config.MAX_PATCHES}


def save_features(path, ids, blocks, meta=None):
    """ids: [n] strings; blocks: [n, len(BLOCKS), HIDDEN] float32."""
    atomic_savez(path, ids=np.asarray(ids, dtype=str), blocks=np.asarray(blocks, np.float32), meta=np.array(json.dumps(meta or feature_meta())))


def load_features(path):
    """-> (ids [n] str array, blocks [n, B, D] float32, meta dict)."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return z["ids"], z["blocks"], meta


def read_labels(path, id_col="id", score_col="score", group_col=None, where=None):
    """Read a csv -> (ids, scores float [n], groups or None). where='col=value' keeps only the rows whose column equals value."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if where:
        col, _, val = where.partition("=")
        rows = [r for r in rows if r[col.strip()].strip() == val.strip()]
    for c in (id_col, score_col) + ((group_col,) if group_col else ()):
        if not rows or c not in rows[0]:
            raise SystemExit(f"{path}: no column '{c}' (columns: {list(rows[0]) if rows else 'none, or no rows left after --where'})")
    ids = [r[id_col] for r in rows]
    groups = [r[group_col] for r in rows] if group_col else None
    return ids, np.array([float(r[score_col]) for r in rows]), groups


def align(feature_ids, label_ids):
    """Feature row of each label id: an exact id match, else a match on the file stem (so 'a.jpg' meets 'a'). -> int array [len(label_ids)]."""
    stem = lambda s: Path(str(s)).stem
    exact = {str(i): k for k, i in enumerate(feature_ids)}
    by_stem = {stem(i): k for k, i in enumerate(feature_ids)}
    rows, missing = [], []
    for i in label_ids:
        k = exact.get(str(i), by_stem.get(stem(i)))
        (rows if k is not None else missing).append(k if k is not None else i)
    if missing:
        raise SystemExit(f"{len(missing)} label ids have no features, e.g. {missing[:3]}")
    return np.array(rows)
