"""Overlays for manual spot checks of the refinement decisions."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .io_yolo import DetSet

COLORS = {
    "sam": (66, 135, 245),               # SAM3 input (thin)
    "yolo": (255, 140, 0),               # YOLO input (thin)
    "confirmed": (40, 200, 70),          # final: SAM3 and YOLO agree
    "sam_only_supported": (240, 220, 40),  # final: SAM3, weak YOLO support
    "sam_only": (255, 255, 255),         # final: SAM3 only
    "added_yolo": (230, 40, 230),        # final: added from YOLO
    "dropped": (230, 30, 30),            # removed by a filter / policy
}


def _rect(draw, b, color, width):
    draw.rectangle([float(b[0]), float(b[1]), float(b[2]), float(b[3])], outline=color, width=width)


def draw_comparison(img_path, sam: DetSet, yolo: DetSet, final: DetSet, dropped: list,
                    out_path, yolo_min_conf: float = 0.25, scale: float = 1.0):
    """Left: inputs (SAM3 blue, YOLO orange). Right: refined labels coloured by decision, removed in red."""
    im = Image.open(img_path).convert("RGB")
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)))
    left, right = im.copy(), im.copy()
    dl, dr = ImageDraw.Draw(left), ImageDraw.Draw(right)
    lw = max(1, round(im.width / 400))
    for b in sam.boxes * scale:
        _rect(dl, b, COLORS["sam"], lw)
    for b, s in zip(yolo.boxes * scale, yolo.scores):
        if s >= yolo_min_conf:
            _rect(dl, [b[0] - 1, b[1] - 1, b[2] + 1, b[3] + 1], COLORS["yolo"], lw)
    for b, f in zip(final.boxes * scale, final.flags):
        _rect(dr, b, COLORS.get(f.split("|")[0], (255, 255, 255)), lw + 1)
    for d in dropped:
        b = [v * scale for v in d["box"]]
        _rect(dr, b, COLORS["dropped"], lw)
        dr.line([b[0], b[1], b[2], b[3]], fill=COLORS["dropped"], width=lw)
    canvas = Image.new("RGB", (im.width * 2 + 8, im.height + 22), (20, 20, 20))
    canvas.paste(left, (0, 22)); canvas.paste(right, (im.width + 8, 22))
    d = ImageDraw.Draw(canvas)
    d.text((4, 4), f"inputs: SAM3 blue ({len(sam)}), YOLO orange (conf>={yolo_min_conf})", fill=(230, 230, 230))
    d.text((im.width + 12, 4), f"refined ({len(final)}): green ok, yellow SAM3+weak, white SAM3 only, "
                               f"magenta added, red removed", fill=(230, 230, 230))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
