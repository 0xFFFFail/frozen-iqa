"""The pinned configuration: every constant that defines the method lives here."""

# Encoder: frozen SigLIP2-so400m NaFlex, a pinned Hub revision.
MODEL_ID = "google/siglip2-so400m-patch16-naflex"
REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"
N_BLOCKS = 27                  # blocks in the vision tower
HIDDEN = 1152                  # width of a block's token states

# Features: masked mean over patch tokens at these one-based blocks, at most MAX_PATCHES patches per image.
BLOCKS = (8, 11, 14)
MAX_PATCHES = 1024

# Reader: closed-form kernel ridge, one Gaussian kernel per block, summed with equal weight.
# Width = multiplier x median pairwise distance of the fit rows (standardised on the fit rows).
MULTS = (0.5, 1.0, 2.0)
PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)
INNER_FOLDS = 5
SEED = 300                     # inner-CV fold assignment
SHARE_MAX = 2000               # up to this many rows, one eigendecomposition serves every penalty; above it, one Cholesky per penalty

# Extraction.
BATCH = 16
CHUNK = 256                    # images per resumable part file
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def as_dict():
    return {"model_id": MODEL_ID, "revision": REVISION, "blocks": list(BLOCKS), "max_patches": MAX_PATCHES,
            "mults": list(MULTS), "penalties": list(PENALTIES), "inner_folds": INNER_FOLDS, "seed": SEED}
