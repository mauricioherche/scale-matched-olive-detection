"""Consensus pre-labels for small, round objects (olives) from several box sources.

All boxes are xyxy in pixels of the full image.

1. Shape filter, in every source: elongated boxes (long side > max_aspect x short side) and
   boxes outside [min_px, max_px] are noise for olives. They are removed, never exported.
2. Per-source de-duplication with `match` (tile fragments, prompt duplicates, offset copies).
3. Cross-source clustering: every box joins the closest cluster it matches, so one olive gives
   one cluster however many sources found it. The cluster box is the weighted mean of its members.
4. Final de-duplication of the clusters (duplicates are merged, their sources pooled), a scale
   filter against the median olive of the image, and the vote:
       olive        found by >= min_votes different sources
       olive_check  found by one source with score >= single_min_score
       dropped      everything else

`match` is size-aware. For boxes of 10 to 30 px, two sources that disagree by a few pixels give
an IoU below 0.5, so IoU alone keeps both boxes. Here two boxes are the same olive when their
centres are closer than center_frac x the smaller box side (and their sizes are similar), when one
box lies mostly inside the other, or when their IoU is high. Two touching olives have centres one
olive apart, so they stay separate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class ConsensusConfig:
    max_aspect: float = 1.6        # long side / short side above this -> noise
    min_px: float = 6.0            # sqrt(w h) below this -> noise
    max_px: float = 160.0          # sqrt(w h) above this -> noise
    max_rel_median: float = 2.5    # final boxes larger than this x the median olive of the image -> noise
    center_frac: float = 0.5       # same olive if centre distance <= this x the smaller box side...
    max_size_ratio: float = 2.0    # ...and the larger box is at most this x the smaller one
    iou: float = 0.35              # same olive if IoU >= this
    ios: float = 0.75              # same olive if intersection / smaller box >= this (nested box)
    min_votes: int = 2             # sources needed for class olive
    single_min_score: float = 0.5  # one-source boxes below this score are dropped, not flagged

    @classmethod
    def from_dict(cls, d: dict | None) -> "ConsensusConfig":
        d = d or {}
        unknown = sorted(set(d) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown consensus settings: {unknown}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def box_size(boxes: np.ndarray) -> np.ndarray:
    """sqrt(w h) of each box."""
    w = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return np.sqrt(w * h)


def shape_mask(boxes: np.ndarray, cfg: ConsensusConfig) -> np.ndarray:
    """True for boxes that can be an olive: close to square and of plausible size."""
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    lo, hi = np.minimum(w, h), np.maximum(w, h)
    s = np.sqrt(np.clip(w, 0, None) * np.clip(h, 0, None))
    return (lo > 0) & (hi <= cfg.max_aspect * lo) & (s >= cfg.min_px) & (s <= cfg.max_px)


def match(box: np.ndarray, boxes: np.ndarray, cfg: ConsensusConfig) -> tuple[np.ndarray, np.ndarray]:
    """Which of `boxes` show the same olive as `box`, and their centre distance / smaller side."""
    if len(boxes) == 0:
        return np.zeros(0, bool), np.zeros(0)
    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:], boxes[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(1)
    a = float(np.prod(box[2:] - box[:2]))
    b = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    iou = inter / (a + b - inter + 1e-9)
    ios = inter / (np.minimum(a, b) + 1e-9)
    sa, sb = np.sqrt(a), np.sqrt(b)
    smin = np.minimum(sa, sb) + 1e-9
    similar = np.maximum(sa, sb) / smin <= cfg.max_size_ratio
    dn = np.linalg.norm((boxes[:, :2] + boxes[:, 2:]) / 2 - (box[:2] + box[2:]) / 2, axis=1) / smin
    same = (iou >= cfg.iou) | (similar & (dn <= cfg.center_frac)) | (similar & (ios >= cfg.ios))
    return same, dn


def dedupe(boxes: np.ndarray, scores: np.ndarray, cfg: ConsensusConfig) -> np.ndarray:
    """Greedy suppression with `match`, highest score first. Returns the kept indices."""
    alive = np.ones(len(boxes), bool)
    keep = []
    for i in np.argsort(-scores, kind="stable"):
        if not alive[i]:
            continue
        alive[i] = False
        keep.append(i)
        rest = np.flatnonzero(alive)
        if len(rest):
            same, _ = match(boxes[i], boxes[rest], cfg)
            alive[rest[same]] = False
    return np.asarray(keep, int)


def cluster(sources: dict[str, tuple], weights: dict[str, float], cfg: ConsensusConfig):
    """Cluster the boxes of all sources. Returns (boxes [K,4], member [K,S] bool, best score [K])."""
    names = list(sources)
    parts = [(np.asarray(b, float).reshape(-1, 4), np.asarray(s, float).reshape(-1), si)
             for si, (b, s) in enumerate(sources.values())]
    n = sum(len(b) for b, _, _ in parts)
    if n == 0:
        return np.zeros((0, 4)), np.zeros((0, len(names)), bool), np.zeros(0)
    B = np.vstack([b for b, _, _ in parts])
    S = np.concatenate([s for _, s, _ in parts])
    I = np.concatenate([np.full(len(b), si) for b, _, si in parts])
    W = np.maximum(S * np.array([weights.get(names[i], 1.0) for i in I]), 1e-6)

    reps, acc, wsum = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros(n)
    member, best = np.zeros((n, len(names)), bool), np.zeros(n)
    k = 0
    for i in np.argsort(-S, kind="stable"):
        j = -1
        if k:
            same, dn = match(B[i], reps[:k], cfg)
            if same.any():
                cand = np.flatnonzero(same)
                j = int(cand[np.argmin(dn[cand])])
        if j < 0:
            j, k = k, k + 1
        acc[j] += B[i] * W[i]
        wsum[j] += W[i]
        reps[j] = acc[j] / wsum[j]
        member[j, I[i]] = True
        best[j] = max(best[j], S[i])
    return reps[:k], member[:k], best[:k]


def merge_duplicates(boxes, member, best, cfg: ConsensusConfig):
    """Suppress clusters that still describe the same olive; the kept one takes their sources."""
    member, best = member.copy(), best.copy()
    order = np.lexsort((-best, -member.sum(1)))  # most sources first, then highest score
    alive = np.ones(len(boxes), bool)
    keep = []
    for i in order:
        if not alive[i]:
            continue
        alive[i] = False
        keep.append(i)
        rest = np.flatnonzero(alive)
        if len(rest):
            same, _ = match(boxes[i], boxes[rest], cfg)
            dup = rest[same]
            if len(dup):
                member[i] |= member[dup].any(0)
                best[i] = max(best[i], best[dup].max())
                alive[dup] = False
    keep = np.asarray(keep, int)
    return boxes[keep], member[keep], best[keep]


def consensus(sources: dict[str, tuple], cfg: ConsensusConfig, weights: dict[str, float] | None = None) -> dict:
    """sources: name -> (boxes [N,4], scores [N]). weights: name -> weight of its boxes in the cluster box.

    Returns boxes, classes (0 olive, 1 olive_check), scores, n_sources, member, names and per-step counts.
    """
    stats: dict[str, float] = {}
    clean = {}
    for name, (b, s) in sources.items():
        b = np.asarray(b, float).reshape(-1, 4)
        s = np.asarray(s, float).reshape(-1)
        ok = shape_mask(b, cfg)
        b, s = b[ok], s[ok]
        keep = dedupe(b, s, cfg)
        stats[f"{name}_boxes"] = int(len(ok))
        stats[f"{name}_noise"] = int((~ok).sum())
        stats[f"{name}_duplicates"] = int(len(b) - len(keep))
        clean[name] = (b[keep], s[keep])

    boxes, member, best = cluster(clean, weights or {}, cfg)
    boxes, member, best = merge_duplicates(boxes, member, best, cfg)
    n_src = member.sum(1)
    size = box_size(boxes)
    ok = shape_mask(boxes, cfg)
    strong = n_src >= cfg.min_votes
    ref_pool = size[strong & ok] if (strong & ok).any() else size[ok]
    ref = float(np.median(ref_pool)) if len(ref_pool) else 0.0
    if ref > 0:
        ok &= size <= cfg.max_rel_median * ref
    olive = ok & strong
    check = ok & ~strong & (best >= cfg.single_min_score)
    keep = olive | check
    stats.update(olives=int(olive.sum()), olive_check=int(check.sum()),
                 dropped_single=int((ok & ~strong & ~check).sum()), dropped_noise=int((~ok).sum()),
                 median_olive_px=round(ref, 1))
    return {
        "boxes": boxes[keep],
        "classes": np.where(olive, 0, 1)[keep],
        "scores": best[keep],
        "n_sources": n_src[keep],
        "member": member[keep],
        "names": list(clean),
        "stats": stats,
    }
