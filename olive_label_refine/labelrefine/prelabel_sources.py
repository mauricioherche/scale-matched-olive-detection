"""Box sources for pre-labelling full images, and their cache.

    Sam3Tiles     SAM 3 text prompts on overlapping tiles cut in memory (no tile files written).
                  Boxes touching an inner tile edge are dropped: with 20% overlap (128 px) the
                  neighbouring tile holds the whole olive.
    SahiDetector  SAHI with a tile-trained Ultralytics model: slices only, no full-image pass
                  (on a 2.7K frame it adds coarse, offset boxes), NMS on IoS 0.5.
    Cache         one .npz per image with the raw boxes and scores of every source, tagged with a
                  hash of the source settings, so the fusion can be re-run in seconds.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .tiling import grid_positions


def sam3_weights(w) -> Path:
    """Local path if given and it exists, otherwise sam3.pt from the Hugging Face cache."""
    if w and str(w).lower() not in ("hf", "auto"):
        p = Path(w).expanduser()
        if p.exists():
            return p
        print(f"sam3 weights not found at {p}, using the Hugging Face cache")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download("facebook/sam3", "sam3.pt"))


def source_id(**params) -> str:
    """Short hash of the settings that change a source's raw predictions."""
    return hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _empty() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((0, 4)), np.zeros(0)


class Sam3Tiles:
    def __init__(self, weights, prompts, conf: float = 0.15, device=None, tile: int = 640,
                 overlap: float = 0.2, edge_margin_px: float = 4):
        from .sam3_infer import Sam3Ultralytics

        self.model = Sam3Ultralytics(weights, {str(p): 0 for p in prompts}, conf=conf, device=device)
        self.tile, self.ov, self.edge = int(tile), int(round(tile * overlap)), float(edge_margin_px)

    def __call__(self, img) -> tuple[np.ndarray, np.ndarray]:
        W, H = img.size
        boxes, scores = [], []
        for y0 in grid_positions(H, self.tile, self.ov):
            for x0 in grid_positions(W, self.tile, self.ov):
                tw, th = min(self.tile, W - x0), min(self.tile, H - y0)
                crop = np.ascontiguousarray(np.asarray(img.crop((x0, y0, x0 + tw, y0 + th)))[:, :, ::-1])  # BGR
                self.model.pred.set_image(crop)
                res = self.model.pred(text=self.model.texts)
                r = res[0] if isinstance(res, (list, tuple)) else res
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                b = r.boxes.xyxy.cpu().numpy().astype(float)
                s = r.boxes.conf.cpu().numpy().astype(float)
                cut = (((x0 > 0) & (b[:, 0] <= self.edge)) | ((x0 + tw < W) & (b[:, 2] >= tw - self.edge))
                       | ((y0 > 0) & (b[:, 1] <= self.edge)) | ((y0 + th < H) & (b[:, 3] >= th - self.edge)))
                boxes.append(b[~cut] + [x0, y0, x0, y0])
                scores.append(s[~cut])
        if not boxes:
            return _empty()
        return np.vstack(boxes), np.concatenate(scores)


class SahiDetector:
    def __init__(self, weights, conf: float = 0.1, device: str = "cuda:0", imgsz: int = 640,
                 tile: int = 640, overlap: float = 0.2):
        from .sahi_infer import load_model

        self.model = load_model(weights, conf, device, imgsz)
        self.tile, self.overlap = int(tile), float(overlap)

    def __call__(self, img) -> tuple[np.ndarray, np.ndarray]:
        from .sahi_infer import predict_sahi

        d, _ = predict_sahi(self.model, img, self.tile, self.overlap, full_pass=False,
                            postprocess="NMS", match_metric="IOS", match_thr=0.5)
        return d.boxes, d.scores


class Cache:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.folder / f"{key}.npz"

    def _load(self, key: str) -> dict:
        p = self._path(key)
        if not p.exists():
            return {}
        with np.load(p) as z:
            return {k: z[k] for k in z.files}

    def get(self, key: str, name: str, sid: str):
        d = self._load(key)
        if f"{name}__sid" not in d or str(d[f"{name}__sid"]) != sid:
            return None
        return d[f"{name}__boxes"].reshape(-1, 4), d[f"{name}__scores"].reshape(-1)

    def size(self, key: str):
        d = self._load(key)
        return tuple(int(v) for v in d["size"]) if "size" in d else None

    def put(self, key: str, name: str, sid: str, boxes, scores, size) -> None:
        d = self._load(key)
        d[f"{name}__boxes"] = np.asarray(boxes, float).reshape(-1, 4)
        d[f"{name}__scores"] = np.asarray(scores, float).reshape(-1)
        d[f"{name}__sid"] = np.array(sid)
        d["size"] = np.asarray(size, int)
        tmp = self.folder / f"{key}.tmp.npz"
        np.savez_compressed(tmp, **d)
        tmp.replace(self._path(key))
