"""Phase 3 — image quality filtering and diverse, background-balanced selection.

Per candidate (thresholds in config.yaml -> filtering):
  * corrupted      preview cannot be read
  * blurry         global Laplacian variance below an absolute floor or a fraction of the per-video
                   median (relative, because textured vs plain backgrounds differ a lot)
  * bad_exposure   too dark / too bright / too many clipped pixels -- ONLY rejected when the cloak
                   prior finds no cloak; otherwise kept and flagged `challenging_exposure`
Then, per video, a quota (balanced between equal share and duration share) is filled with
greedy farthest-point sampling on [grayscale thumbnail + rough cloak-shape thumbnail], subject to
  * temporal_redundancy  |frame - selected frame| < min_frame_gap
  * near_duplicate       SSIM(thumbnail, a selected thumbnail) >= ssim_dup_threshold
Unselected-but-valid frames are recorded as `spare_not_selected` (usable later if more data is needed).
Cloak-free still photos are added as negative samples.

Outputs: metadata/selected_frames.csv, rejected/rejected_frames.csv, rejected/<reason>/ (hardlinks to previews).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get_logger, load_config, load_inventory, p, read_csv, seed_everything, write_csv  # noqa: E402

log = get_logger("filter")

SEL_FIELDS = [
    "image_id", "sample_type", "background_id", "video_id", "source_video", "frame_number", "timestamp_s",
    "orig_width", "orig_height", "lap_var", "mean_gray", "green_frac", "phash", "nn_ssim", "qc_flags",
    "preview_path", "fullres_path",
]
REJ_FIELDS = ["image_id", "background_id", "video_id", "frame_number", "timestamp_s", "reason", "detail", "preview_path"]


def quality_check(r: dict, vid_med: float, fc: dict) -> tuple[str | None, str, list[str]]:
    flags = []
    lv = float(r["lap_var"])
    if lv < fc["blur_abs_min"] or lv < fc["blur_rel_threshold"] * vid_med:
        return "blurry", f"lap_var={lv:.1f} video_median={vid_med:.1f}", flags
    mg, fd, fb, gf = float(r["mean_gray"]), float(r["frac_dark"]), float(r["frac_bright"]), float(r["green_frac"])
    bad = mg < fc["dark_mean_min"] or mg > fc["bright_mean_max"] or fd > fc["clip_frac_max"] or fb > fc["clip_frac_max"]
    if bad:
        if gf < 0.01:
            return "bad_exposure", f"mean={mg} dark={fd} bright={fb}", flags
        flags.append("challenging_exposure")
    if r.get("lap_var_roi") and float(r["lap_var_roi"]) < 0.2 * vid_med:
        flags.append("cloak_motion_blur")
    if gf < 0.002:
        flags.append("possible_negative")
    return None, "", flags


def select_diverse(ids, frames, feats, thumbs, quota, min_gap, ssim_thr):
    """Greedy farthest-point sampling with temporal-gap and SSIM near-duplicate constraints."""
    n = len(ids)
    selected: list[int] = []
    mind = np.full(n, np.inf)
    blocked = np.zeros(n, bool)
    order_start = int(np.argmax(feats[:, -1]))  # deterministic start: frame with most cloak-like pixels
    cur = order_start
    while len(selected) < quota:
        selected.append(cur)
        blocked |= np.abs(frames - frames[cur]) < min_gap
        d = np.linalg.norm(feats - feats[cur], axis=1)
        mind = np.minimum(mind, d)
        nxt = None
        for cand in np.argsort(-mind):  # farthest first
            if blocked[cand] or mind[cand] == 0:
                continue
            # SSIM vs the few most similar selected frames
            sd = np.linalg.norm(feats[selected] - feats[cand], axis=1)
            near = [selected[k] for k in np.argsort(sd)[:3]]
            if max(ssim(thumbs[cand], thumbs[j], data_range=255) for j in near) >= ssim_thr:
                blocked[cand] = True
                continue
            nxt = int(cand)
            break
        if nxt is None:
            break
        cur = nxt
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed_everything(cfg["seed"])
    fc = cfg["filtering"]
    meta, cand_dir, rej_dir = p(cfg, "metadata"), p(cfg, "candidates"), p(cfg, "rejected")
    cands = read_csv(meta / "candidates.csv")
    if not cands:
        sys.exit("metadata/candidates.csv missing: run extract_frames.py candidates first")
    inv = load_inventory(cfg)
    stills_dir = p(cfg, "source_dir")

    neg_rows = []
    if fc["include_still_negatives"]:
        for v in inv:
            if not v["paired_still"]:
                continue
            sp = stills_dir / v["paired_still"]
            im = cv2.imread(str(sp))
            if im is None:
                log.warning("still %s unreadable", sp)
                continue
            neg_rows.append({
                "image_id": f"{v['background_id']}_still01", "sample_type": "negative_still",
                "background_id": v["background_id"], "video_id": v["video_id"], "source_video": v["paired_still"],
                "frame_number": "", "timestamp_s": "", "orig_width": im.shape[1], "orig_height": im.shape[0],
                "phash": str(imagehash.phash(Image.open(sp))), "qc_flags": "still_photo;cloak_free_by_capture",
                "fullres_path": str(sp),
            })

    budget = int(round(fc["target_total"] * fc["oversample"])) - len(neg_rows)
    durs = {v["video_id"]: float(v["duration_s"]) for v in inv}
    tot = sum(durs.values())
    w = fc["alloc_equal_weight"]
    quotas = {k: int(round(budget * (w / len(durs) + (1 - w) * d / tot))) for k, d in durs.items()}
    log.info("Selection budget %d video frames (+%d still negatives); quotas %s", budget, len(neg_rows), quotas)

    selected_rows, rejected_rows = [], []
    for v in inv:
        vid = v["video_id"]
        rows = [r for r in cands if r["video_id"] == vid]
        npz = np.load(cand_dir / "features" / f"{vid}.npz")
        idmap = {i: k for k, i in enumerate(npz["ids"].tolist())}
        vid_med = float(np.median([float(r["lap_var"]) for r in rows]))
        ok_rows, ok_idx = [], []
        for r in rows:
            if cv2.imread(str(ROOT / r["preview_path"])) is None:
                rejected_rows.append({**r, "reason": "corrupted", "detail": "preview unreadable"})
                continue
            reason, detail, flags = quality_check(r, vid_med, fc)
            if reason:
                rejected_rows.append({**r, "reason": reason, "detail": detail})
                continue
            r["qc_flags"] = ";".join(flags)
            ok_rows.append(r)
            ok_idx.append(idmap[r["image_id"]])
        thumbs = npz["thumbs"][ok_idx]
        g = npz["gthumbs"][ok_idx].astype(np.float32) / 255.0
        small_t = np.stack([cv2.resize(t, (32, 57), interpolation=cv2.INTER_AREA) for t in thumbs]).astype(np.float32)
        small_g = np.stack([cv2.resize(t, (32, 57), interpolation=cv2.INTER_AREA) for t in g])
        tz = (small_t - small_t.mean(axis=(1, 2), keepdims=True)) / (small_t.std(axis=(1, 2), keepdims=True) + 1e-6)
        # cloak-shape features weighted x2: shape/position diversity matters most for segmentation
        feats = np.concatenate([tz.reshape(len(tz), -1) * 0.5, small_g.reshape(len(g), -1) * 2.0,
                                np.array([[float(r["green_frac"])] for r in ok_rows])], axis=1)
        frames = np.array([int(r["frame_number"]) for r in ok_rows])
        sel = select_diverse([r["image_id"] for r in ok_rows], frames, feats, thumbs, quotas[vid],
                             fc["min_frame_gap"], fc["ssim_dup_threshold"])
        sel_set = set(sel)
        sel_frames = frames[sel]
        for k, r in enumerate(ok_rows):
            if k in sel_set:
                others = [j for j in sel if j != k]
                nn = max((ssim(thumbs[k], thumbs[j], data_range=255) for j in
                          [others[q] for q in np.argsort(np.linalg.norm(feats[others] - feats[k], axis=1))[:3]]),
                         default=0.0) if others else 0.0
                selected_rows.append({**r, "sample_type": "video_frame", "nn_ssim": round(float(nn), 4),
                                      "fullres_path": f"candidates/selected/{r['image_id']}.jpg"})
                continue
            gap = int(np.min(np.abs(sel_frames - frames[k])))
            near = [sel[q] for q in np.argsort(np.linalg.norm(feats[sel] - feats[k], axis=1))[:3]]
            s = max(ssim(thumbs[k], thumbs[j], data_range=255) for j in near)
            if gap < fc["min_frame_gap"]:
                reason, detail = "temporal_redundancy", f"{gap} frames from a selected frame"
            elif s >= fc["ssim_dup_threshold"]:
                reason, detail = "near_duplicate", f"ssim={s:.3f}"
            else:
                reason, detail = "spare_not_selected", f"quota filled; max ssim to selected={s:.3f}"
            rejected_rows.append({**r, "reason": reason, "detail": detail})
        log.info("%s %s: %d candidates, %d passed QC, %d selected (quota %d)", v["background_id"], vid,
                 len(rows), len(ok_rows), len(sel), quotas[vid])

    # cross-video duplicate check (pHash) among the selection
    hashes = [(r["image_id"], r["video_id"], imagehash.hex_to_hash(r["phash"])) for r in selected_rows + neg_rows]
    xdup = 0
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if hashes[i][1] != hashes[j][1] and hashes[i][2] - hashes[j][2] <= fc["phash_dup_distance"]:
                xdup += 1
                log.warning("cross-video near-duplicate: %s ~ %s", hashes[i][0], hashes[j][0])
    log.info("cross-video pHash duplicates: %d", xdup)

    all_sel = selected_rows + neg_rows
    write_csv(meta / "selected_frames.csv", all_sel, SEL_FIELDS)
    # rejected/: hardlinks (no extra disk) grouped by reason + CSV with reasons
    if rej_dir.exists():
        for sub in rej_dir.iterdir():
            if sub.is_dir():
                shutil.rmtree(sub)
    for r in rejected_rows:
        d = rej_dir / r["reason"]
        d.mkdir(parents=True, exist_ok=True)
        src = ROOT / r["preview_path"]
        dst = d / src.name
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    write_csv(rej_dir / "rejected_frames.csv", rejected_rows, REJ_FIELDS)
    c = Counter(r["reason"] for r in rejected_rows)
    log.info("Selected %d (%d video frames + %d negatives). Rejected/unused: %s",
             len(all_sel), len(selected_rows), len(neg_rows), dict(c))
    log.info("QC flags among selected: %s",
             dict(Counter(f for r in selected_rows for f in r.get("qc_flags", "").split(";") if f)))


if __name__ == "__main__":
    main()
