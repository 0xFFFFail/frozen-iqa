"""Block features from the frozen encoder: masked mean over patch tokens at the pinned blocks.

The tower is cut after the last wanted block (nothing later is computed). Images are fed at fp32 through the
NaFlex processor with at most MAX_PATCHES patches. Work is written in part files, so a rerun resumes.
"""
import hashlib
import json
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import config
from .features import atomic_savez, feature_meta, save_features


class _Stop(Exception):
    """Raised by the last wanted block's hook: the forward pass ends there."""


def list_images(source):
    """A directory (searched recursively; id = path relative to it) or a text file with one image path per line (id = the line as written).
    -> (ids, paths)"""
    source = Path(source)
    if source.is_dir():
        paths = sorted(p for p in source.rglob("*") if p.suffix.lower() in config.IMAGE_SUFFIXES)
        return [p.relative_to(source).as_posix() for p in paths], paths
    lines = [ln.strip() for ln in source.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines, [Path(ln) if Path(ln).is_absolute() else source.parent / ln for ln in lines]


class Encoder:
    """The frozen tower with block hooks. model_path overrides the pinned Hub source."""

    def __init__(self, device=None, model_path=None):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        src, rev = (model_path, None) if model_path else (config.MODEL_ID, config.REVISION)
        self.proc = AutoProcessor.from_pretrained(src, backend="pil", revision=rev)
        self.model = AutoModel.from_pretrained(src, revision=rev, dtype=torch.float32, attn_implementation="sdpa").to(self.device).eval()
        layers = self.model.vision_model.encoder.layers
        assert len(layers) == config.N_BLOCKS, f"{len(layers)} vision blocks, expected {config.N_BLOCKS}"
        self.store, last = {}, max(config.BLOCKS) - 1
        for k in set(b - 1 for b in config.BLOCKS):
            layers[k].register_forward_hook(lambda m, i, o, k=k: self._hook(k, o, last))

    def _hook(self, k, out, last):
        self.store[k] = out[0] if isinstance(out, tuple) else out
        if k == last:
            raise _Stop

    def encode(self, images):
        """PIL images -> [len(images), len(BLOCKS), HIDDEN] float32."""
        torch = self.torch
        inp = self.proc(images=list(images), return_tensors="pt", max_num_patches=config.MAX_PATCHES)
        inp = {k: v.to(self.device) for k, v in inp.items() if hasattr(v, "to")}
        with torch.inference_mode():
            try:
                self.model.get_image_features(**inp)
            except _Stop:
                pass
            mask = inp["pixel_attention_mask"].float().unsqueeze(-1)              # [B, T, 1]: valid patch tokens
            feats = [(self.store[b - 1].float() * mask).sum(1) / mask.sum(1) for b in config.BLOCKS]
            return torch.stack(feats, 1).cpu().numpy()


def _file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _digest(entries):
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def extract(images, out, device=None, model_path=None, batch=config.BATCH, chunk=config.CHUNK, workers=4, progress=True):
    """Cache block features of every image in `images` (directory or list file) to `out` (.npz). Interrupted runs resume from the part files next to it."""
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from PIL import Image

    out = Path(out)
    ids, paths = list_images(images)
    if not ids:
        raise SystemExit(f"no images found in {images}")
    if batch < 1 or chunk < 1:
        raise ValueError("batch and chunk sizes must be positive")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    meta = feature_meta()
    if model_path is not None:
        model_path = Path(model_path).resolve(strict=True)
        # from_pretrained reads the configs, tokenizer and weight files in this directory.
        model_files = sorted(p for p in model_path.iterdir() if p.is_file())
        meta.update(model_id="local", revision=_digest([(p.name, _file_digest(p)) for p in model_files]))
    source_files = [(str(p.resolve()), _file_digest(p)) for p in paths]
    run = _digest([list(zip(ids, source_files, strict=True)), meta, config.HIDDEN, config.N_BLOCKS,
                   device, batch, chunk, torch.__version__, version("transformers"), version("pillow")])
    parts = out.with_name(out.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    spans = [(i, min(i + chunk, len(ids))) for i in range(0, len(ids), chunk)]
    todo, chunks = [], {}
    for lo, hi in spans:
        path = parts / f"{lo:08d}.npz"
        if not path.exists():
            todo.append((lo, hi))
            continue
        with np.load(path, allow_pickle=False) as part:
            if "run" not in part or str(part["run"]) != run or part["ids"].tolist() != ids[lo:hi]:
                raise SystemExit(f"{path} is from a different or unverifiable extraction; remove {parts} to restart")
            blocks = part["blocks"]
            if blocks.shape != (hi - lo, len(config.BLOCKS), config.HIDDEN) or blocks.dtype != np.float32:
                raise ValueError(f"{path} has an invalid feature array")
            chunks[lo] = blocks
    enc, load_s, done = None, 0.0, 0

    def read(p):
        with Image.open(p) as im:
            return im.convert("RGB")
    if todo:
        t = time.perf_counter()
        enc = Encoder(device, model_path)
        load_s = time.perf_counter() - t
    t0 = time.perf_counter()                                  # encoding time excludes the model load
    with ThreadPoolExecutor(workers) as pool:
        for lo, hi in todo:
            feats = []
            for b in range(lo, hi, batch):
                feats.append(enc.encode(list(pool.map(read, paths[b:min(b + batch, hi)]))))
            chunks[lo] = np.concatenate(feats)
            atomic_savez(parts / f"{lo:08d}.npz", run=np.array(run), ids=np.array(ids[lo:hi]), blocks=chunks[lo])
            done += hi - lo
            if progress:
                print(f"extracted {hi}/{len(ids)} images ({done / (time.perf_counter() - t0):.1f} img/s on {enc.device})", flush=True)
    save_features(out, ids, np.concatenate([chunks[lo] for lo, _ in spans]),
                  {**meta, "model_load_seconds": load_s, "encode_seconds": time.perf_counter() - t0})
    shutil.rmtree(parts)
    return out
