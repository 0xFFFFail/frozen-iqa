"""Block features from the frozen encoder: masked mean over patch tokens at the pinned blocks.

The tower is cut after the last wanted block (nothing later is computed). Images are fed at fp32 through the
NaFlex processor with at most MAX_PATCHES patches. Work is written in part files, so a rerun resumes.
"""
import shutil
import time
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
    """The frozen tower with block hooks. model_path overrides the Hub id (a local copy of the same revision)."""

    def __init__(self, device=None, model_path=None):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        src, rev = (model_path, None) if model_path else (config.MODEL_ID, config.REVISION)
        try:
            self.proc = AutoProcessor.from_pretrained(src, backend="pil", revision=rev)
        except TypeError:                                     # older transformers: no `backend` argument
            self.proc = AutoProcessor.from_pretrained(src, use_fast=False, revision=rev)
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


def extract(images, out, device=None, model_path=None, batch=config.BATCH, chunk=config.CHUNK, workers=4, progress=True):
    """Cache block features of every image in `images` (directory or list file) to `out` (.npz). Interrupted runs resume from the part files next to it."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    out = Path(out)
    ids, paths = list_images(images)
    if not ids:
        raise SystemExit(f"no images found in {images}")
    parts = out.with_name(out.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    spans = [(i, min(i + chunk, len(ids))) for i in range(0, len(ids), chunk)]
    todo = [s for s in spans if not (parts / f"{s[0]:08d}.npz").exists()]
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
            atomic_savez(parts / f"{lo:08d}.npz", ids=np.array(ids[lo:hi]), blocks=np.concatenate(feats))
            done += hi - lo
            if progress:
                print(f"extracted {hi}/{len(ids)} images ({done / (time.perf_counter() - t0):.1f} img/s on {enc.device})", flush=True)
    chunks = [np.load(parts / f"{lo:08d}.npz") for lo, _ in spans]
    got = np.concatenate([c["ids"] for c in chunks])
    if list(got) != ids:
        raise SystemExit(f"{parts} holds parts from a different image list; delete it to start over")
    save_features(out, got, np.concatenate([c["blocks"] for c in chunks]), {**feature_meta(), "model_load_seconds": load_s, "encode_seconds": time.perf_counter() - t0})
    shutil.rmtree(parts)
    return out
