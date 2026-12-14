"""Pilot: compare annotation methods (HSV, HSV+GrabCut, SAM 2.1 with HSV-derived prompts) on a small,
deterministic, multi-background sample, and render side-by-side overlays for human inspection.

Output: reports/pilot/panels/*.jpg, reports/pilot/pilot_sheet_*.jpg, reports/pilot/pilot_metrics.csv
Nothing here is written to the dataset; it only informs the method choice.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cloak_seg import Sam2Segmenter, Timer, grabcut_mask, hsv_mask, iou, n_components, overlay, prompts_from_hsv, sam_with_refine  # noqa: E402
from common import ROOT, get_logger, load_config, p, read_csv, seed_everything, write_csv  # noqa: E402

log = get_logger("pilot")


def pick_pilot(sel: list[dict], per_bg: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    bgs = sorted({r["background_id"] for r in sel})
    for bg in bgs:
        vids = [r for r in sel if r["background_id"] == bg and r["sample_type"] == "video_frame"]
        vids.sort(key=lambda r: float(r["green_frac"]))
        pick = [vids[-1], vids[0]]  # largest and smallest visible cloak
        rest = [r for r in vids if r not in pick]
        pick += rng.sample(rest, max(0, per_bg - 2))
        out += pick
    # two still negatives with likely distractors
    out += [r for r in sel if r["sample_type"] == "negative_still" and r["background_id"] in ("bg02", "bg08")]
    return out


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--per-bg", type=int, default=2)
    ap.add_argument("--no-sam", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed_everything(cfg["seed"])
    sc = cfg["segmentation"]
    out = p(cfg, "pilot")
    (out / "panels").mkdir(parents=True, exist_ok=True)
    sel = read_csv(p(cfg, "metadata") / "selected_frames.csv")
    pilot = pick_pilot(sel, a.per_bg, cfg["seed"])
    log.info("Pilot sample: %d images", len(pilot))
    sam = None
    if not a.no_sam:
        sam = Sam2Segmenter(ROOT / sc["sam2_checkpoint"], sc["sam2_config"], sc["threads"])
    rows, panels = [], []
    for r in pilot:
        sc = {**cfg["segmentation"], **cfg["segmentation"].get("hsv_overrides", {}).get(r["background_id"], {})}
        path = ROOT / r["fullres_path"] if not Path(r["fullres_path"]).is_absolute() else Path(r["fullres_path"])
        bgr = cv2.imread(str(path))
        H, W = bgr.shape[:2]
        scale = sc["work_width"] / W
        small = cv2.resize(bgr, (sc["work_width"], int(round(H * scale))), interpolation=cv2.INTER_AREA)
        with Timer() as t_h:
            m_hsv_s = hsv_mask(small, sc)
        with Timer() as t_g:
            m_gc_s = grabcut_mask(small, m_hsv_s)
        pr = prompts_from_hsv(small, m_hsv_s, scale, sc)
        m_sam = np.zeros((H, W), np.uint8)
        score, t_sam, refined = float("nan"), 0.0, False
        if sam is not None and pr.box is not None:
            with Timer() as t_s:
                hsv_full = cv2.resize(m_hsv_s, (W, H), interpolation=cv2.INTER_NEAREST)
                m_sam, score, pr, refined = sam_with_refine(sam, bgr, pr, sc, hsv_full)
            t_sam = t_s.dt
        up = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)  # noqa: E731
        m_hsv, m_gc = up(m_hsv_s), up(m_gc_s)
        row = {
            "image_id": r["image_id"], "background_id": r["background_id"], "sample_type": r["sample_type"],
            "area_hsv": round((m_hsv > 0).mean(), 4), "area_grabcut": round((m_gc > 0).mean(), 4),
            "area_sam": round((m_sam > 0).mean(), 4), "iou_sam_hsv": round(iou(m_sam, m_hsv), 3),
            "iou_sam_grabcut": round(iou(m_sam, m_gc), 3), "iou_grabcut_hsv": round(iou(m_gc, m_hsv), 3),
            "sam_score": round(score, 3), "sam_components": n_components(m_sam),
            "t_hsv_s": round(t_h.dt, 3), "t_grabcut_s": round(t_g.dt, 3), "t_sam_s": round(t_sam, 2),
            "n_pos": len(pr.pos), "n_neg": len(pr.neg), "refined": int(refined),
        }
        rows.append(row)
        # panel: original | HSV | GrabCut | SAM2 (+prompts)
        pw = 360
        s2 = pw / W
        sm = lambda im: cv2.resize(im, (pw, int(H * s2)), interpolation=cv2.INTER_AREA)  # noqa: E731
        smm = lambda m: cv2.resize(m, (pw, int(H * s2)), interpolation=cv2.INTER_NEAREST)  # noqa: E731
        base = sm(bgr)
        tiles = [
            label(base.copy(), f"{r['image_id']}"),
            label(overlay(base, smm(m_hsv), (255, 0, 255)), f"HSV a={row['area_hsv']:.2f}"),
            label(overlay(base, smm(m_gc), (255, 128, 0)), f"GrabCut a={row['area_grabcut']:.2f}"),
            label(overlay(base, smm(m_sam), (0, 0, 255), prompts=pr, scale=s2),
                  f"SAM2 a={row['area_sam']:.2f} iou/hsv={row['iou_sam_hsv']:.2f}"),
            label(cv2.cvtColor(smm(m_sam), cv2.COLOR_GRAY2BGR), "SAM2 binary mask"),
        ]
        panel = np.hstack(tiles)
        cv2.imwrite(str(out / "panels" / f"{r['image_id']}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 85])
        panels.append(panel)
        log.info("%s %s", r["image_id"], {k: row[k] for k in ("area_sam", "iou_sam_hsv", "sam_score", "t_sam_s", "refined")})
    write_csv(out / "pilot_metrics.csv", rows)
    # sheets of 4 panels each for review
    for k in range(0, len(panels), 4):
        grp = panels[k : k + 4]
        h = max(x.shape[0] for x in grp)
        grp = [cv2.copyMakeBorder(x, 0, h - x.shape[0] + 6, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in grp]
        cv2.imwrite(str(out / f"pilot_sheet_{k // 4 + 1:02d}.jpg"), np.vstack(grp), [cv2.IMWRITE_JPEG_QUALITY, 82])
    vids = [x for x in rows if x["sample_type"] == "video_frame"]
    log.info("mean SAM time %.1fs/img; mean IoU(SAM,HSV)=%.3f; mean IoU(SAM,GrabCut)=%.3f",
             np.mean([x["t_sam_s"] for x in vids]), np.mean([x["iou_sam_hsv"] for x in vids]),
             np.mean([x["iou_sam_grabcut"] for x in vids]))


if __name__ == "__main__":
    main()
