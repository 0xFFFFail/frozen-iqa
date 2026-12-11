"""frozen-iqa: a frozen SigLIP2 encoder plus a closed-form kernel-ridge reader for image quality."""
from .config import as_dict as get_config
from .features import load_features, save_features
from .pipeline import fit, score
from .reader import Reader, fit_reader

__version__ = "0.1.0"
__all__ = ["extract", "fit", "score", "fit_reader", "Reader", "load_features", "save_features", "get_config"]


def extract(*args, **kwargs):
    """See frozen_iqa.encode.extract (imported lazily: it needs torch)."""
    from .encode import extract as _extract
    return _extract(*args, **kwargs)
