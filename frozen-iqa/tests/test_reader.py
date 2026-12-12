import numpy as np
import pytest

from frozen_iqa import config, evaluate, pipeline
from frozen_iqa.features import align, feature_meta, save_features
from frozen_iqa.reader import Reader, fit_reader


def synthetic(n, seed=0, blocks=3, dim=12):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, blocks, dim)).astype(np.float32)
    y = X[:, 0, 0] + 0.5 * X[:, 1, 1] + 0.1 * rng.normal(size=n)
    return X, y


def test_round_trip_through_files(tmp_path):
    """features + labels csv -> fit -> saved model -> score csv: the saved model scores exactly like the one in memory and has learned the signal."""
    X, y = synthetic(160)
    ids = [f"img{i}.jpg" for i in range(len(y))]
    save_features(tmp_path / "f.npz", ids, X)
    (tmp_path / "l.csv").write_text("id,score,set\n" + "\n".join(f"img{i},{float(y[i])!r},{'training' if i < 120 else 'test'}" for i in range(len(y))))   # ids without extension: matched by stem
    reader = pipeline.fit(tmp_path / "f.npz", tmp_path / "l.csv", tmp_path / "m.npz", where="set=training", verbose=False)
    _, scores = pipeline.score(tmp_path / "m.npz", tmp_path / "f.npz", tmp_path / "s.csv")
    assert len((tmp_path / "s.csv").read_text().splitlines()) == len(y) + 1
    assert np.abs(scores - reader.predict(X)).max() == 0
    assert reader.info["n"] == 120 and (reader.mult, reader.lam) in {(m, l) for m in config.MULTS for l in config.PENALTIES}
    assert evaluate.srcc(scores[120:], y[120:]) > 0.8


def test_filename_join_refuses_ambiguous_or_reused_rows(tmp_path):
    ids = ["train/a.jpg", "test/a.png"]
    assert align(ids, ["train/a", "a.png"]).tolist() == [0, 1]
    with pytest.raises(SystemExit, match="ambiguous"):
        align(ids, ["a"])
    with pytest.raises(SystemExit, match="same feature row"):
        align(ids, ["train/a.jpg", "a.jpg"])
    with pytest.raises(SystemExit, match="duplicate feature id"):
        align(["a.jpg", "a.jpg"], ["a.jpg"])
    save_features(tmp_path / "features.npz", ids, np.zeros((2, 3, 1)))
    labels = tmp_path / "labels.csv"
    labels.write_text("id,score,set\ntrain/a,1,training\na.jpg,2,test\n")
    with pytest.raises(SystemExit, match="selected and excluded labels overlap"):
        pipeline.fit(tmp_path / "features.npz", labels, tmp_path / "model.npz", where="set=training")


def test_saved_reader_rejects_incompatible_feature_archives(tmp_path):
    X, y = synthetic(12)
    ids = [f"img{i}.jpg" for i in range(len(y))]
    meta = {**feature_meta(), "model_id": "local", "revision": "source-digest"}
    save_features(tmp_path / "fit.npz", ids, X, meta)
    (tmp_path / "labels.csv").write_text("id,score\n" + "\n".join(f"{i},{v}" for i, v in zip(ids, y)))
    model = tmp_path / "model.npz"
    pipeline.fit(tmp_path / "fit.npz", tmp_path / "labels.csv", model, setting=(1, 1), verbose=False)
    for field, blocks, new_meta in [
        ("revision", X, {**meta, "revision": "another-source"}),
        ("blocks", X[:, ::-1], {**meta, "blocks": meta["blocks"][::-1]}),
        ("dimensions", X[:, :, :-1], meta),
        ("max_patches", X, {**meta, "max_patches": 512}),
    ]:
        save_features(tmp_path / "score.npz", ids, blocks, new_meta)
        with pytest.raises(ValueError, match=field):
            pipeline.score(model, tmp_path / "score.npz")


def test_fit_requires_finite_scalar_targets_and_usable_folds():
    X, y = synthetic(12)
    groups = np.repeat(np.arange(3), 4)
    reader = fit_reader(X, y[:, None], groups=groups)
    assert reader.info["folds"] == 3 and reader.predict(X).shape == y.shape
    with pytest.raises(ValueError, match="two folds"):
        fit_reader(X, y, groups=np.zeros(len(y)))
    y[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_reader(X, y, setting=(1, 1))


@pytest.mark.parametrize("cholesky", [False, True])
def test_solve_matches_brute_force(monkeypatch, cholesky):
    """The package's kernel solve (eigendecomposition path and Cholesky path) equals a plain numpy computation of the stated formula."""
    monkeypatch.setattr(config, "SHARE_MAX", 0 if cholesky else 2000)
    n = 52  # an even number of unordered pairs distinguishes the two median formulas
    Xtr, ytr = synthetic(n, seed=1)
    Xte, _ = synthetic(10, seed=2)
    mult, lam = 1.0, 10.0
    K, Kt = 0, 0
    for b in range(3):
        A = Xtr[:, b].astype(float)
        mu, sd = A.mean(0), A.std(0)
        A, T = (A - mu) / sd, (Xte[:, b].astype(float) - mu) / sd
        D = np.linalg.norm(A[:, None] - A[None], axis=-1)
        width = mult * np.median(D[~np.eye(n, dtype=bool)])
        K, Kt = K + np.exp(-D ** 2 / (2 * width ** 2)), Kt + np.exp(-np.linalg.norm(T[:, None] - A[None], axis=-1) ** 2 / (2 * width ** 2))
    ym = ytr.mean()
    want = (Kt / 3) @ np.linalg.solve(K / 3 + lam * np.eye(n), ytr - ym) + ym
    got = fit_reader(Xtr, ytr, setting=(mult, lam)).predict(Xte)
    assert np.abs(got - want).max() < 1e-9


def test_nulls_are_undefined_not_zero():
    """Common-fit within-cell SRCC: a constant predictor is undefined (NaN), a perfect one scores 1, a jittered constant scores about 0."""
    rng = np.random.default_rng(0)
    n_item, n_cell = 12, 6
    item, cell = np.repeat(np.arange(n_item), n_cell), np.tile(np.arange(n_cell), n_item)
    y = rng.normal(size=n_item * n_cell)
    sets = evaluate.held_out_sets(range(n_item), 3)
    W = evaluate.group_weights(np.arange(n_item), 50, seed=1)

    def score(pred):
        return evaluate.common_fit_within_cell([pred] * len(sets), y, item, cell, sets, W)
    assert np.isnan(score(np.full_like(y, 3.0))).all()
    assert np.allclose(score(y)[0], 1.0)
    assert abs(score(rng.normal(size=len(y)))[0]) < 0.15


def test_weighted_srcc_and_paired_bootstrap():
    """With unit weights the weighted Spearman is scipy's (ties included); a paired bootstrap of a predictor against itself has difference exactly 0."""
    rng = np.random.default_rng(3)
    y, p = rng.integers(0, 6, 200).astype(float), rng.normal(size=200)
    assert abs(evaluate.weighted_srcc(p, y, np.ones((1, 200)))[0] - evaluate.srcc(p, y)) < 1e-12
    r = evaluate.paired_bootstrap(p, p, y, np.arange(200) // 4, n_boot=40)
    assert r["a_minus_b"]["point"] == 0 and r["a_minus_b"]["ci95"] == [0, 0]


def test_evaluation_rejects_missing_items_or_data():
    y = np.arange(3, dtype=float)
    W = np.ones((1, 3))
    with pytest.raises(ValueError, match="distinct known items"):
        evaluate.common_fit_within_cell([y], y, ["A", "C", "D"], [0, 0, 0], [("A", "B")], W)
    with pytest.raises(ValueError, match="zip"):
        evaluate.common_fit_within_cell([y], y, ["A", "C", "D"], [0, 0, 0], [("A", "C"), ("A", "D")], W)
    with pytest.raises(ValueError, match="zip"):
        evaluate.paired_gap([W], [W, W])
    with pytest.raises(ValueError, match="finite"):
        evaluate.weighted_srcc([0, 1, np.nan], y, W)
