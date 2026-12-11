"""Optional: refit on cached real KonIQ-10k features and match a stored result. Skipped unless the files are present.

Looks in <repo>/local/ (git-ignored), or in the folder named by FROZEN_IQA_REAL_DIR, for
  koniq_blocks.npy       block features [10073, 3, 1152] (blocks 8 / 11 / 14, 1,024 patches)
  koniq_reference.npz    fit_idx, fit_y, test_idx, test_y, stored_pred (the earlier engine's test predictions), settings (width multiplier, penalty)
"""
import os
from pathlib import Path

import numpy as np
import pytest

from frozen_iqa import evaluate
from frozen_iqa.reader import fit_reader

DIR = Path(os.environ.get("FROZEN_IQA_REAL_DIR", Path(__file__).resolve().parents[1] / "local"))


@pytest.mark.skipif(not (DIR / "koniq_blocks.npy").exists() or not (DIR / "koniq_reference.npz").exists(),
                    reason=f"real KonIQ features/reference not found in {DIR}; set FROZEN_IQA_REAL_DIR to run this test")
def test_refit_matches_stored_predictions():
    X, R = np.load(DIR / "koniq_blocks.npy"), np.load(DIR / "koniq_reference.npz")
    reader = fit_reader(X[R["fit_idx"]], R["fit_y"], setting=tuple(R["settings"]))
    pred = reader.predict(X[R["test_idx"]])
    assert np.abs(pred - R["stored_pred"]).max() < 1e-8
    assert abs(evaluate.srcc(pred, R["test_y"]) - evaluate.srcc(R["stored_pred"], R["test_y"])) < 1e-9
