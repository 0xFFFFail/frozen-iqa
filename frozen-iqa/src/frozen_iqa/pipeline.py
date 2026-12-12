"""File-level steps shared by the CLI and Python callers: fit from feature + label files, score from a model + feature file."""
import csv
import time

from . import config
from .features import align, feature_signature, load_features, read_label_split
from .reader import Reader, fit_reader


def fit(feats, labels, out, id_col="id", score_col="score", group_col=None, where=None, setting=None, seed=config.SEED, verbose=True):
    """Fit the reader on the labelled rows of `feats`, save it to `out`, return the Reader."""
    ids, X, meta = load_features(feats)
    signature = feature_signature(meta, X.shape[1:])
    lab_ids, y, groups, excluded = read_label_split(labels, id_col, score_col, group_col, where)
    rows = align(ids, lab_ids, excluded_ids=excluded)
    t0 = time.perf_counter()
    reader = fit_reader(X[rows], y, groups=groups, setting=setting, seed=seed)
    reader.info["feature_signature"] = signature
    reader.save(out)
    if verbose:
        i = reader.info
        how = "given" if setting is not None else f"chosen by {i['folds']}-fold inner CV in {i['cv_seconds']:.1f} s"
        print(f"fit on {i['n']} images: width x{i['mult']:g}, penalty {i['penalty']:g} ({how}); final fit {i['final_fit_seconds']:.1f} s; total {time.perf_counter() - t0:.1f} s")
    return reader


def score(model, feats, out=None):
    """Score every row of `feats` with a saved model -> (ids, scores); written as csv (id,score) when `out` is given."""
    ids, X, meta = load_features(feats)
    reader = Reader.load(model)
    expected = reader.info.get("feature_signature")
    if expected is None:
        raise ValueError("saved reader has no verified feature provenance; refit it before scoring")
    actual = feature_signature(meta, X.shape[1:])
    for field, value in actual.items():
        if expected.get(field) != value:
            raise ValueError(f"incompatible feature {field}: expected {expected.get(field)!r}, got {value!r}")
    scores = reader.predict(X)
    if out:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "score"])
            w.writerows(zip(ids, (repr(float(s)) for s in scores)))
    return ids, scores
