"""Feature files (npz) and label files (csv): reading, writing and aligning rows by image id."""
import csv
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import numpy as np

from . import config


def atomic_savez(path, **arrays):
    """Write an npz next to its final name, then rename: an interrupted write never leaves a half file."""
    path = Path(path)
    f = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def feature_meta():
    return {"model_id": config.MODEL_ID, "revision": config.REVISION, "blocks": list(config.BLOCKS), "max_patches": config.MAX_PATCHES}


def save_features(path, ids, blocks, meta=None):
    """ids: [n] strings; blocks: [n, len(BLOCKS), HIDDEN] float32."""
    atomic_savez(path, ids=np.asarray(ids, dtype=str), blocks=np.asarray(blocks, np.float32), meta=np.array(json.dumps(meta or feature_meta())))


def load_features(path):
    """-> (ids [n] str array, blocks [n, B, D] float32, meta dict)."""
    with np.load(path, allow_pickle=False) as z:
        ids, blocks = z["ids"], z["blocks"]
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    if ids.ndim != 1 or blocks.ndim != 3 or len(ids) != len(blocks):
        raise ValueError("feature archive needs one id per row of [n, blocks, dimensions] features")
    return ids, blocks, meta


def feature_signature(meta, shape):
    """The encoder and feature layout a file-level reader expects at score time."""
    keys = ("model_id", "revision", "blocks", "max_patches")
    if not isinstance(meta, dict) or any(k not in meta for k in keys):
        raise ValueError("feature archive is missing encoder metadata")
    if not isinstance(meta["blocks"], list) or len(meta["blocks"]) != shape[0]:
        raise ValueError("feature block metadata does not match the feature array")
    return {**{k: meta[k] for k in keys}, "dimensions": shape[1]}


def read_labels(path, id_col="id", score_col="score", group_col=None, where=None):
    """Read a csv -> (ids, scores float [n], groups or None). where='col=value' keeps only the rows whose column equals value."""
    return read_label_split(path, id_col, score_col, group_col, where)[:3]


def read_label_split(path, id_col, score_col, group_col, where):
    """Read selected labels and the IDs excluded by the split filter."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    excluded = []
    if where:
        col, _, val = where.partition("=")
        col, val = col.strip(), val.strip()
        selected = []
        for row in rows:
            if row[col].strip() == val:
                selected.append(row)
            else:
                excluded.append(row[id_col])
        rows = selected
    for c in (id_col, score_col) + ((group_col,) if group_col else ()):
        if not rows or c not in rows[0]:
            raise SystemExit(f"{path}: no column '{c}' (columns: {list(rows[0]) if rows else 'none, or no rows left after --where'})")
    ids = [r[id_col] for r in rows]
    groups = [r[group_col] for r in rows] if group_col else None
    return ids, np.array([float(r[score_col]) for r in rows]), groups, excluded


def align(feature_ids, label_ids, excluded_ids=()):
    """Resolve exact ids, directory-preserving stems, or unique bare filenames/stems."""
    exact, by_path, by_name, by_stem = {}, {}, {}, {}
    for k, image_id in enumerate(map(str, feature_ids)):
        if image_id in exact:
            raise SystemExit(f"duplicate feature id {image_id!r}")
        exact[image_id] = k
        p = PurePosixPath(image_id.replace("\\", "/"))
        by_path.setdefault(p.with_suffix(""), []).append(k)
        by_name.setdefault(p.name, []).append(k)
        by_stem.setdefault(p.stem, []).append(k)

    def candidates(i):
        if i in exact:
            return [exact[i]]
        p = PurePosixPath(i.replace("\\", "/"))
        if p.parent == PurePosixPath("."):
            return by_name.get(p.name) or by_stem.get(p.stem, [])
        return by_path.get(p.with_suffix(""), [])

    rows, missing, used = [], [], set()
    for i in map(str, label_ids):
        matches = candidates(i)
        if len(matches) > 1:
            raise SystemExit(f"ambiguous feature match for label id {i!r}")
        if not matches:
            missing.append(i)
            continue
        k = matches[0]
        if k in used:
            raise SystemExit(f"multiple label ids resolve to the same feature row (including {i!r})")
        used.add(k)
        rows.append(k)
    if missing:
        raise SystemExit(f"{len(missing)} label ids have no features, e.g. {missing[:3]}")
    for i in set(map(str, excluded_ids)):
        if not used.isdisjoint(candidates(i)):
            raise SystemExit(f"selected and excluded labels overlap at feature row for {i!r}")
    return np.array(rows, dtype=int)
