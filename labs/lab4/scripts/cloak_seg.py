"""Cloak segmentation methods shared by annotate_masks.py, the pilot and the review tool.

Methods
  hsv      colour threshold + morphology (baseline; also used to build prompts / QA)
  grabcut  OpenCV GrabCut initialised from an HSV trimap (lightweight, no model download)
  sam2     SAM 2.1 image predictor prompted with an HSV-derived box + positive/negative points

HSV is never the final label for sam2: it only proposes WHERE the cloak probably is; SAM decides
the actual boundary. Disagreement between the two is used as a QA signal for human review.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------------------------- HSV
def hsv_mask(bgr: np.ndarray, sc: dict) -> np.ndarray:
    """Binary uint8 (0/255) cloak-colour mask at the image's resolution."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(sc["hsv_lower"], np.uint8), np.array(sc["hsv_upper"], np.uint8))
    k = max(3, int(round(min(bgr.shape[:2]) * sc["morph_kernel_frac"])) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    return keep_large_components(m, sc["min_component_frac"])


def keep_large_components(m: np.ndarray, min_frac: float) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    out = np.zeros_like(m)
    min_area = min_frac * m.size
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    return out


def not_cloak_colour(bgr: np.ndarray, sc: dict) -> np.ndarray:
    """Pixels that are clearly NOT cloak-coloured (grey/black/skin/other hue). Used for negative points."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0].astype(int), hsv[..., 1].astype(int)
    lo, hi = sc["neg_hue_exclude"]
    return ((s < sc["neg_max_sat"]) | (h < lo) | (h > hi)).astype(np.uint8) * 255


# ------------------------------------------------------------------------------------------ prompts
@dataclass
class Prompts:
    box: list[float] | None = None                       # x0,y0,x1,y1 in full-res pixels
    pos: list[list[float]] = field(default_factory=list)  # [[x,y],...]
    neg: list[list[float]] = field(default_factory=list)

    def to_dict(self):
        return {"box": self.box, "pos": self.pos, "neg": self.neg}

    @staticmethod
    def from_dict(d):
        return Prompts(d.get("box"), d.get("pos", []), d.get("neg", []))


def _peaks(dt: np.ndarray, k: int, min_val: float, suppress: int) -> list[tuple[int, int]]:
    dt = dt.copy()
    pts = []
    for _ in range(k):
        y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
        if dt[y, x] < min_val:
            break
        pts.append((int(x), int(y)))
        cv2.circle(dt, (int(x), int(y)), suppress, 0, -1)
    return pts


def prompts_from_hsv(small: np.ndarray, m_small: np.ndarray, scale: float, sc: dict) -> Prompts:
    """Derive SAM prompts on a downscaled image; returned coordinates are full-resolution."""
    if m_small.sum() == 0:
        return Prompts()
    H, W = m_small.shape
    ys, xs = np.nonzero(m_small)
    pad = sc["box_pad_frac"] * max(H, W)
    box = [max(0, xs.min() - pad), max(0, ys.min() - pad), min(W - 1, xs.max() + pad), min(H - 1, ys.max() + pad)]
    # positive points: interior maxima of the distance transform, at least one per large component
    pos = []
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m_small > 0).astype(np.uint8), 8)
    comps = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    budget = sc["n_pos_points"]
    for rank, i in enumerate(comps):
        comp = (lab == i).astype(np.uint8)
        dt = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        k = max(1, budget - len(pos)) if rank == 0 else 1
        k = min(k, max(1, budget // 2)) if rank == 0 and len(comps) > 1 else k
        pos += _peaks(dt, k, 3.0, int(max(H, W) * 0.08))
        if len(pos) >= budget + 2:
            break
    # negative points: solid, clearly non-cloak regions inside the box (person torso/face, wall)
    x0, y0, x1, y1 = [int(v) for v in box]
    nc = not_cloak_colour(small, sc)
    nc[m_small > 0] = 0
    region = np.zeros_like(nc)
    region[y0 : y1 + 1, x0 : x1 + 1] = nc[y0 : y1 + 1, x0 : x1 + 1]
    # stay away from the cloak boundary
    far = cv2.distanceTransform((m_small == 0).astype(np.uint8), cv2.DIST_L2, 5)
    dt = cv2.distanceTransform((region > 0).astype(np.uint8), cv2.DIST_L2, 5)
    dt[far < sc["neg_min_dist_frac"] * max(H, W)] = 0
    neg = _peaks(dt, sc["n_neg_points"], sc["neg_min_dist_frac"] * max(H, W) * 0.5, int(max(H, W) * 0.08))
    s = 1.0 / scale
    return Prompts([float(v * s) for v in box], [[x * s, y * s] for x, y in pos], [[x * s, y * s] for x, y in neg])


# ---------------------------------------------------------------------------------------- GrabCut
def grabcut_mask(small: np.ndarray, m_small: np.ndarray, iters: int = 4) -> np.ndarray:
    if m_small.sum() == 0:
        return np.zeros_like(m_small)
    k = max(3, int(min(m_small.shape) * 0.02) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    gc = np.full(m_small.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(m_small, ker, iterations=3) > 0] = cv2.GC_PR_BGD
    gc[m_small > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(m_small, ker, iterations=2) > 0] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return m_small
    return np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


# ------------------------------------------------------------------------------------------- SAM 2
class Sam2Segmenter:
    def __init__(self, ckpt: str | Path, model_cfg: str, threads: int | None = None):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        model = build_sam2(model_cfg, str(ckpt), device="cpu")
        self.pred = SAM2ImagePredictor(model)

    def segment(self, rgb: np.ndarray, pr: Prompts, multimask: bool = True):
        """Returns (list of candidate masks bool HxW, scores)."""
        with self.torch.inference_mode():
            self.pred.set_image(rgb)
            pts = pr.pos + pr.neg
            kw = {}
            if pts:
                kw["point_coords"] = np.array(pts, np.float32)
                kw["point_labels"] = np.array([1] * len(pr.pos) + [0] * len(pr.neg), np.int32)
            if pr.box is not None:
                kw["box"] = np.array(pr.box, np.float32)
            masks, scores, _ = self.pred.predict(multimask_output=multimask, **kw)
        return masks.astype(bool), scores


def sam_with_refine(seg: "Sam2Segmenter", bgr: np.ndarray, pr: Prompts, sc: dict, hsv_full: np.ndarray,
                    allow_refine: bool = True):
    """Run SAM, choose the candidate with best (score + agreement with the colour prior), post-process.
    If sizeable colour-prior regions remain outside the mask (e.g. a second hanging part of the cloak),
    add one positive point per such region and re-run once; keep whichever result agrees better.
    Returns (mask uint8 0/255, score, prompts actually used, refined: bool)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def once(p: Prompts):
        masks, scores = seg.segment(rgb, p)
        cand = [(0.5 * float(s) + 0.5 * iou(m, hsv_full), k) for k, (m, s) in enumerate(zip(masks, scores))]
        best = max(cand)[1]
        return postprocess(masks[best].astype(np.uint8) * 255, sc, hsv_full > 0), float(scores[best])

    m, score = once(pr)
    if not allow_refine:
        return m, score, pr, False
    unc = ((hsv_full > 0) & (m == 0)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(unc, 8)
    min_a = sc.get("refine_min_uncovered_frac", 0.004) * unc.size
    extra = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_a:
            dt = cv2.distanceTransform((lab == i).astype(np.uint8), cv2.DIST_L2, 5)
            y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
            extra.append([float(x), float(y)])
    if not extra:
        return m, score, pr, False
    pr2 = Prompts(pr.box, pr.pos + extra, pr.neg)
    if pr2.box is not None:  # grow box to include the new points
        xs = [p[0] for p in extra] + [pr2.box[0], pr2.box[2]]
        ys = [p[1] for p in extra] + [pr2.box[1], pr2.box[3]]
        pr2.box = [min(xs), min(ys), max(xs), max(ys)]
    m2, s2 = once(pr2)
    if iou(m2, hsv_full) > iou(m, hsv_full) + 0.01:
        return m2, s2, pr2, True
    return m, score, pr, False


# ----------------------------------------------------------------------------------- post-process
def postprocess(mask: np.ndarray, sc: dict, support: np.ndarray | None = None) -> np.ndarray:
    """Remove tiny islands (unless supported by the colour prior) and fill only TINY holes.
    Larger holes are genuine gaps (e.g. between arm and cloak) and are kept."""
    m = (mask > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    min_area = sc["min_island_frac"] * m.size
    for i in range(1, n):
        comp = lab == i
        if stats[i, cv2.CC_STAT_AREA] >= min_area or (support is not None and support[comp].mean() > 0.5
                                                        and stats[i, cv2.CC_STAT_AREA] >= min_area * 0.1):
            out[comp] = 1
    inv = (1 - out).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, 4)
    max_hole = sc["max_hole_fill_frac"] * m.size
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        touches = x == 0 or y == 0 or x + w == m.shape[1] or y + h == m.shape[0]
        if not touches and a <= max_hole:
            out[lab == i] = 1
    return out * 255


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def n_components(m: np.ndarray) -> int:
    return cv2.connectedComponents((m > 0).astype(np.uint8), 8)[0] - 1


def overlay(bgr: np.ndarray, m: np.ndarray, color=(255, 0, 255), alpha=0.5, prompts: Prompts | None = None,
            scale: float = 1.0) -> np.ndarray:
    out = bgr.copy()
    sel = m > 0
    out[sel] = (out[sel] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    cnts, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), max(1, int(2 * scale)))
    if prompts is not None:
        r = max(4, int(10 * scale))
        if prompts.box:
            x0, y0, x1, y1 = [int(v * scale) for v in prompts.box]
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), max(1, int(2 * scale)))
        for x, y in prompts.pos:
            cv2.circle(out, (int(x * scale), int(y * scale)), r, (0, 200, 0), -1)
            cv2.circle(out, (int(x * scale), int(y * scale)), r, (255, 255, 255), 2)
        for x, y in prompts.neg:
            cv2.circle(out, (int(x * scale), int(y * scale)), r, (0, 0, 255), -1)
            cv2.circle(out, (int(x * scale), int(y * scale)), r, (255, 255, 255), 2)
    return out


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t
