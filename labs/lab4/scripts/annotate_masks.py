"""Phase 4 — automatic segmentation annotation (SAM 2.1 + HSV-derived prompts).

For every selected image:
  video_frame     HSV colour prior -> box + positive/negative points -> SAM 2.1 (3 candidate masks)
                  -> pick the candidate with the best (SAM score + agreement with prior)
                  -> post-process (drop tiny islands, fill only tiny holes; genuine gaps are kept)
                  -> automatic QA flags.
  negative_still  cloak-free by capture -> all-black mask. If the colour prior fires on a green
                  distractor it is recorded as a hard negative (`green_distractor_present`).
Afterwards a temporal pass compares each frame with its temporally nearest selected frame
(area jump / shape drift).

Masks: single-channel PNG, 0 = background, 255 = cloak, original resolution.
  review/masks_auto/<id>.png   untouched automatic result (audit trail)
  review/masks/<id>.png        CURRENT mask (auto, or the human correction)
  review/prompts/<id>.json     prompts used, so the review tool can edit/regenerate
Status file metadata/annotation_status.csv. Rows already marked human_approved / corrected /
rejected are NEVER overwritten (manual work is preserved across re-runs).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cloak_seg import Prompts, Sam2Segmenter, hsv_mask, iou, n_components, prompts_from_hsv, sam_with_refine  # noqa: E402
from common import ROOT, get_logger, load_config, p, read_csv, seed_everything, write_csv  # noqa: E402

log = get_logger("annotate")
HUMAN = {"human_approved", "corrected", "rejected"}
STATUS_FIELDS = [
    "image_id", "sample_type", "background_id", "video_id", "frame_number", "timestamp_s", "status", "method",
    "sam_score", "iou_hsv", "area_frac", "n_components", "qa_flags", "qc_flags", "reviewer", "review_note",
    "updated_at",
]


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def image_path(r: dict) -> Path:
    fp = Path(r["fullres_path"])
    return fp if fp.is_absolute() else ROOT / fp


def annotate_one(r: dict, seg: Sam2Segmenter | None, cfg: dict, prompts_override: Prompts | None = None):
    """Returns (mask uint8 0/255 full-res, info dict, prompts)."""
    sc = {**cfg["segmentation"], **cfg["segmentation"].get("hsv_overrides", {}).get(r["background_id"], {})}
    qa = cfg["qa"]
    bgr = cv2.imread(str(image_path(r)))
    if bgr is None:
        raise IOError(f"unreadable image {image_path(r)}")
    H, W = bgr.shape[:2]
    scale = sc["work_width"] / W
    small = cv2.resize(bgr, (sc["work_width"], int(round(H * scale))), interpolation=cv2.INTER_AREA)
    m_hsv_s = hsv_mask(small, sc)
    hsv_full = cv2.resize(m_hsv_s, (W, H), interpolation=cv2.INTER_NEAREST)
    flags = []
    if r["sample_type"] == "negative_still":
        m = np.zeros((H, W), np.uint8)
        if (m_hsv_s > 0).mean() > 0:
            flags.append("green_distractor_present")
        flags.append("verify_empty")
        return m, {"method": "empty_by_capture", "sam_score": "", "iou_hsv": "", "flags": flags,
                   "hsv_area": round(float((m_hsv_s > 0).mean()), 4)}, Prompts()
    pr = prompts_override or prompts_from_hsv(small, m_hsv_s, scale, sc)
    if pr.box is None and not pr.pos:
        flags.append("unexpected_empty_auto")
        return np.zeros((H, W), np.uint8), {"method": "no_prompt_empty", "sam_score": "", "iou_hsv": "",
                                            "flags": flags}, pr
    m, score, pr, refined = sam_with_refine(seg, bgr, pr, sc, hsv_full, allow_refine=prompts_override is None)
    i_h = iou(m, hsv_full)
    area = float((m > 0).mean())
    nc = n_components(m)
    if area == 0:
        flags.append("unexpected_empty_auto")
    if 0 < area < qa["small_mask_review_frac"]:
        flags.append("small_mask")
    if area > qa["max_area_frac"]:
        flags.append("very_large_mask")
    if i_h < qa["min_iou_hsv"]:
        flags.append("sam_hsv_disagree")
    if score < qa["min_sam_score"]:
        flags.append("low_sam_score")
    if nc > qa["max_components"]:
        flags.append("disconnected_regions")
    return m, {"method": "sam2.1_small+hsv_prompts", "sam_score": round(score, 4), "iou_hsv": round(i_h, 4),
               "flags": flags, "refined": int(refined)}, pr


def save_status(path: Path, status: dict[str, dict], order: dict[str, int] | None = None) -> None:
    """Write the status CSV, re-reading it first so human decisions saved meanwhile are never lost."""
    for s in read_csv(path):
        if s["status"] in HUMAN:
            status[s["image_id"]] = s
    rows = list(status.values())
    if order:
        rows.sort(key=lambda s: order.get(s["image_id"], 1e9))
    write_csv(path, rows, STATUS_FIELDS)


def temporal_qa(status: dict[str, dict], cfg: dict) -> None:
    """Flag area jumps / shape drift between temporally adjacent selected frames of the same video."""
    qa = cfg["qa"]
    mdir = p(cfg, "review") / "masks"
    by_vid: dict[str, list[dict]] = {}
    for s in status.values():
        if s["sample_type"] == "video_frame" and s["status"] not in HUMAN:
            by_vid.setdefault(s["video_id"], []).append(s)
    for vid, rows in by_vid.items():
        rows.sort(key=lambda s: int(s["frame_number"]))
        small = {}
        for s in rows:
            m = cv2.imread(str(mdir / f"{s['image_id']}.png"), cv2.IMREAD_GRAYSCALE)
            small[s["image_id"]] = cv2.resize(m, (108, 192), interpolation=cv2.INTER_AREA) > 127 if m is not None else None
        for i, s in enumerate(rows):
            flags = [f for f in s["qa_flags"].split(";") if f and f not in ("area_jump", "possible_drift")]
            nbrs = [rows[j] for j in (i - 1, i + 1) if 0 <= j < len(rows)]
            nbrs = [n for n in nbrs if abs(float(n["timestamp_s"]) - float(s["timestamp_s"])) <= qa["area_jump_max_gap_s"]]
            a = float(s["area_frac"] or 0)
            for n in nbrs:
                b = float(n["area_frac"] or 0)
                if min(a, b) > 0 and max(a, b) / min(a, b) > qa["area_jump_ratio"]:
                    flags.append("area_jump")
                ms, mn = small[s["image_id"]], small[n["image_id"]]
                if ms is not None and mn is not None and a > 0.02 and b > 0.02:
                    if iou(ms, mn) < qa["drift_iou_min"]:
                        flags.append("possible_drift")
            s["qa_flags"] = ";".join(dict.fromkeys(flags))
            s["status"] = "needs_review" if s["qa_flags"] else "auto_generated"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=0, help="process at most N images (debug)")
    ap.add_argument("--force", action="store_true", help="re-annotate auto masks (never human-reviewed ones)")
    ap.add_argument("--backgrounds", default="", help="comma-separated background ids to restrict to (e.g. bg02)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed_everything(cfg["seed"])
    rv = p(cfg, "review")
    for d in ("masks", "masks_auto", "prompts"):
        (rv / d).mkdir(parents=True, exist_ok=True)
    meta = p(cfg, "metadata")
    sel = read_csv(meta / "selected_frames.csv")
    status = {s["image_id"]: s for s in read_csv(meta / "annotation_status.csv")}
    todo = []
    for r in sel:
        s = status.get(r["image_id"])
        if s and s["status"] in HUMAN:
            continue
        if not a.force and s and (rv / "masks" / f"{r['image_id']}.png").exists():
            continue
        todo.append(r)
    if a.backgrounds:
        keep = {b.strip() for b in a.backgrounds.split(",")}
        todo = [r for r in todo if r["background_id"] in keep]
    if a.limit:
        todo = todo[: a.limit]
    log.info("%d selected images, %d to annotate (%d already done / human-reviewed)", len(sel), len(todo),
             len(sel) - len(todo))
    lock = rv / ".annotate.lock"
    lock.write_text(str(os.getpid()))
    try:
        run(todo, status, sel, cfg, rv, meta)
    finally:
        lock.unlink(missing_ok=True)


def run(todo, status, sel, cfg, rv, meta):
    seg = None
    if any(r["sample_type"] == "video_frame" for r in todo):
        sc = cfg["segmentation"]
        ck = ROOT / sc["sam2_checkpoint"]
        if not ck.exists():
            sys.exit(f"SAM 2.1 checkpoint missing: {ck}\nDownload: wget -O {ck} {sc['sam2_url']}")
        seg = Sam2Segmenter(ck, sc["sam2_config"], sc["threads"])
    for k, r in enumerate(tqdm(todo, desc="annotating")):
        iid = r["image_id"]
        try:
            m, info, pr = annotate_one(r, seg, cfg)
        except Exception as e:  # keep going; record failure honestly
            log.exception("%s failed: %s", iid, e)
            status[iid] = {**{f: r.get(f, "") for f in STATUS_FIELDS}, "status": "needs_review", "method": "failed",
                           "qa_flags": f"annotation_error:{type(e).__name__}", "updated_at": now()}
            continue
        cv2.imwrite(str(rv / "masks_auto" / f"{iid}.png"), m)
        cv2.imwrite(str(rv / "masks" / f"{iid}.png"), m)
        (rv / "prompts" / f"{iid}.json").write_text(json.dumps({**pr.to_dict(), **{
            k2: v for k2, v in info.items() if k2 != "flags"}}, indent=1))
        status[iid] = {
            "image_id": iid, "sample_type": r["sample_type"], "background_id": r["background_id"],
            "video_id": r["video_id"], "frame_number": r["frame_number"], "timestamp_s": r["timestamp_s"],
            "status": "needs_review" if info["flags"] else "auto_generated", "method": info["method"],
            "sam_score": info["sam_score"], "iou_hsv": info["iou_hsv"],
            "area_frac": round(float((m > 0).mean()), 5), "n_components": n_components(m),
            "qa_flags": ";".join(info["flags"]), "qc_flags": r.get("qc_flags", ""), "reviewer": "",
            "review_note": "", "updated_at": now(),
        }
        if k % 20 == 0:
            save_status(meta / "annotation_status.csv", status)  # checkpoint
    temporal_qa(status, cfg)
    order = {r["image_id"]: i for i, r in enumerate(sel)}
    save_status(meta / "annotation_status.csv", status, order)
    rows = list(status.values())
    from collections import Counter
    log.info("status: %s", dict(Counter(s["status"] for s in rows)))
    log.info("qa flags: %s", dict(Counter(f for s in rows for f in s["qa_flags"].split(";") if f)))


if __name__ == "__main__":
    main()
