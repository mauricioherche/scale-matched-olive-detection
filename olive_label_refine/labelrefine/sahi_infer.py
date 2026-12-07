"""SAHI sliced inference with an Ultralytics model trained on tiles.

The image is cut into slices of the training tile size (e.g. 640, overlap 0.2), each slice is
predicted at its native resolution, optionally one extra full-image pass is added (for large
objects), and everything is merged (NMS / NMM). This keeps the object scale the model saw in
training, which is why a tile-trained model works better with SAHI than on the downscaled image.
"""
from __future__ import annotations

import time

import numpy as np
from PIL import ImageDraw, ImageFont

from .io_yolo import DetSet


def load_model(weights, conf: float = 0.25, device: str = "cuda:0", imgsz: int = 640):
    from sahi import AutoDetectionModel
    return AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(weights),
                                              confidence_threshold=conf, device=device,
                                              image_size=imgsz)


def _to_detset(object_prediction_list) -> DetSet:
    if not object_prediction_list:
        return DetSet()
    b = np.array([o.bbox.to_xyxy() for o in object_prediction_list], dtype=np.float64)
    s = np.array([o.score.value for o in object_prediction_list])
    c = np.array([o.category.id for o in object_prediction_list], dtype=int)
    return DetSet(b, s, c)


def predict_sahi(model, image, slice_size: int = 640, overlap: float = 0.2, full_pass: bool = True,
                 postprocess: str = "NMS", match_metric: str = "IOS", match_thr: float = 0.5):
    """image: PIL image or path. Returns (DetSet, seconds)."""
    from sahi.predict import get_sliced_prediction
    t = time.perf_counter()
    r = get_sliced_prediction(image, model, slice_height=slice_size, slice_width=slice_size,
                              overlap_height_ratio=overlap, overlap_width_ratio=overlap,
                              perform_standard_pred=full_pass, postprocess_type=postprocess,
                              postprocess_match_metric=match_metric,
                              postprocess_match_threshold=match_thr, verbose=0)
    return _to_detset(r.object_prediction_list), time.perf_counter() - t


def predict_standard(model, image):
    """Conventional inference: the whole image resized to the model's image_size."""
    from sahi.predict import get_prediction
    t = time.perf_counter()
    r = get_prediction(image, model, verbose=0)
    return _to_detset(r.object_prediction_list), time.perf_counter() - t


def draw(image, d: DetSet, title: str, out_path, color=(255, 230, 0), max_side: int = 2400):
    im = image.copy()
    s = min(1.0, max_side / max(im.size))
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)))
    dr = ImageDraw.Draw(im)
    lw = max(2, round(im.width / 900))
    for b in d.boxes * s:
        dr.rectangle(b.tolist(), outline=color, width=lw)
    try:
        font = ImageFont.load_default(size=max(14, im.width // 70))
    except TypeError:
        font = ImageFont.load_default()
    dr.rectangle([0, 0, im.width, font.size + 12], fill=(20, 20, 20))
    dr.text((8, 5), f"{title}: {len(d)} detections", fill=(235, 235, 235), font=font)
    im.save(out_path, quality=90)
