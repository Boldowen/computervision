"""Phase 2 — frame extraction.

Two stages (both deterministic and resumable):

  candidates  Decode every video once, keep every `candidate_step`-th frame as a candidate.
              For each candidate save a small preview JPEG + QC metrics + diversity features.
              Full-resolution frames are NOT stored here (4K frames would not fit on disk).
              Output: candidates/previews/*.jpg, candidates/features/<video>.npz,
                      metadata/candidates.csv
  fullres     Re-decode each video and save the frames listed in metadata/selected_frames.csv
              (written by filter_frames.py) at ORIGINAL resolution to candidates/selected/.
              Each saved frame is cross-checked against its preview.

Image IDs are deterministic: <background_id>_<video_id>_frame<NNNNN>  (e.g. bg03_video03_frame00420).
Resume: a video is skipped when its .done marker exists; a full-res frame is skipped when it exists.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_logger, load_config, load_inventory, p, read_csv, write_csv  # noqa: E402

log = get_logger("extract")

CAND_FIELDS = [
    "image_id", "background_id", "video_id", "source_video", "frame_number", "timestamp_s",
    "orig_width", "orig_height", "lap_var", "lap_var_roi", "mean_gray", "frac_dark", "frac_bright",
    "green_frac", "phash", "preview_path",
]


def image_id(bg: str, vid: str, frame: int) -> str:
    return f"{bg}_{vid}_frame{frame:05d}"


def rough_green(bgr_small: np.ndarray, lo, hi) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))


def frame_metrics(frame: np.ndarray, ecfg: dict) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    h, w = frame.shape[:2]
    pw = ecfg["preview_width"]
    preview = cv2.resize(frame, (pw, int(round(h * pw / w))), interpolation=cv2.INTER_AREA)
    half = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    g_half = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(g_half, cv2.CV_64F)
    green = rough_green(half, ecfg["hsv_lower"], ecfg["hsv_upper"])
    roi = cv2.dilate(green, np.ones((15, 15), np.uint8)) > 0
    g_prev = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    tw, th = ecfg["thumb_size"]
    thumb = cv2.resize(g_prev, (tw, th), interpolation=cv2.INTER_AREA)
    gthumb = cv2.resize(rough_green(preview, ecfg["hsv_lower"], ecfg["hsv_upper"]), (tw, th),
                        interpolation=cv2.INTER_AREA)
    m = {
        "orig_width": w, "orig_height": h,
        "lap_var": round(float(lap.var()), 3),
        "lap_var_roi": round(float(lap[roi].var()), 3) if roi.sum() > 500 else "",
        "mean_gray": round(float(g_prev.mean()), 2),
        "frac_dark": round(float((g_prev < 10).mean()), 4),
        "frac_bright": round(float((g_prev > 245).mean()), 4),
        "green_frac": round(float((green > 0).mean()), 4),
        "phash": str(imagehash.phash(Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)))),
    }
    return m, preview, thumb, gthumb


def stage_candidates(cfg: dict) -> None:
    ecfg = cfg["extraction"]
    cand_dir = p(cfg, "candidates")
    prev_dir, feat_dir = cand_dir / "previews", cand_dir / "features"
    prev_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    csv_path = p(cfg, "metadata") / "candidates.csv"
    rows = read_csv(csv_path)
    inv = load_inventory(cfg)
    if not inv:
        sys.exit("video_inventory.csv missing: run audit_videos.py first")
    step = int(ecfg["candidate_step"])
    for v in inv:
        bg, vid = v["background_id"], v["video_id"]
        done = feat_dir / f"{vid}.done"
        if done.exists():
            log.info("%s already extracted, skipping (resume)", vid)
            continue
        rows = [r for r in rows if r["video_id"] != vid]  # drop partial rows from an interrupted run
        cap = cv2.VideoCapture(v["path"])
        if not cap.isOpened():
            log.error("cannot open %s", v["path"])
            continue
        fps = float(v["fps"])
        n = int(v["frame_count_decoded"])
        thumbs, gthumbs, ids = [], [], []
        idx = 0
        pbar = tqdm(total=n, desc=f"{bg} {vid}", unit="f", leave=False)
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    log.warning("%s frame %d failed to decode", vid, idx)
                else:
                    iid = image_id(bg, vid, idx)
                    m, preview, thumb, gthumb = frame_metrics(frame, ecfg)
                    pp = prev_dir / f"{iid}.jpg"
                    cv2.imwrite(str(pp), preview, [cv2.IMWRITE_JPEG_QUALITY, ecfg["preview_jpeg_quality"]])
                    rows.append({
                        "image_id": iid, "background_id": bg, "video_id": vid, "source_video": v["filename"],
                        "frame_number": idx, "timestamp_s": round(idx / fps, 3),
                        "preview_path": str(pp.relative_to(cand_dir.parent)), **m,
                    })
                    thumbs.append(thumb)
                    gthumbs.append(gthumb)
                    ids.append(iid)
            idx += 1
            pbar.update(1)
        pbar.close()
        cap.release()
        np.savez_compressed(feat_dir / f"{vid}.npz", ids=np.array(ids), thumbs=np.stack(thumbs),
                            gthumbs=np.stack(gthumbs))
        write_csv(csv_path, rows, CAND_FIELDS)  # checkpoint after every video
        done.write_text(f"{len(ids)} candidates\n")
        log.info("%s %s: %d frames decoded, %d candidates", bg, vid, idx, len(ids))
    log.info("Total candidates: %d -> %s", len(rows), csv_path)


def stage_fullres(cfg: dict) -> None:
    ecfg = cfg["extraction"]
    sel = read_csv(p(cfg, "metadata") / "selected_frames.csv")
    if not sel:
        sys.exit("metadata/selected_frames.csv missing: run filter_frames.py first")
    out = p(cfg, "candidates") / "selected"
    out.mkdir(parents=True, exist_ok=True)
    inv = {v["video_id"]: v for v in load_inventory(cfg)}
    by_vid: dict[str, dict[int, dict]] = {}
    for r in sel:
        if r.get("sample_type", "video_frame") != "video_frame":
            continue
        by_vid.setdefault(r["video_id"], {})[int(r["frame_number"])] = r
    q = [cv2.IMWRITE_JPEG_QUALITY, ecfg["fullres_jpeg_quality"]]
    for vid, frames in by_vid.items():
        todo = {f: r for f, r in frames.items() if not (out / f"{r['image_id']}.jpg").exists()}
        if not todo:
            log.info("%s: all %d full-res frames present (resume)", vid, len(frames))
            continue
        cap = cv2.VideoCapture(inv[vid]["path"])
        last = max(todo)
        idx = 0
        pbar = tqdm(total=len(todo), desc=f"fullres {vid}", leave=False)
        while idx <= last and cap.grab():
            if idx in todo:
                ok, frame = cap.retrieve()
                r = todo[idx]
                if ok:
                    # consistency check: re-extracted frame must match its preview
                    prev = cv2.imread(str(p(cfg, "candidates").parent / r["preview_path"]))
                    small = cv2.resize(frame, (prev.shape[1], prev.shape[0]), interpolation=cv2.INTER_AREA)
                    diff = float(np.abs(small.astype(np.int16) - prev.astype(np.int16)).mean())
                    if diff > 6:
                        log.warning("%s: full-res frame differs from preview (mean abs diff %.1f)", r["image_id"], diff)
                    tmp = out / f".{r['image_id']}.tmp.jpg"
                    cv2.imwrite(str(tmp), frame, q)
                    tmp.rename(out / f"{r['image_id']}.jpg")
                else:
                    log.error("%s: decode failed", r["image_id"])
                pbar.update(1)
            idx += 1
        pbar.close()
        cap.release()
        log.info("%s: saved %d full-res frames", vid, len(todo))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["candidates", "fullres"], nargs="?", default="candidates")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    stage_candidates(cfg) if a.stage == "candidates" else stage_fullres(cfg)


if __name__ == "__main__":
    main()
