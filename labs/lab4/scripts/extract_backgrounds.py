"""Phase 6 — clean background references.

1. Video search: frames where the colour prior finds no cloak (green_frac < threshold) are listed as
   *cloak-free candidates*. Whether the person is also absent cannot be verified automatically
   without a person detector, so candidates are only listed for MANUAL verification; nothing from
   the videos is labelled "clean" automatically, and the first frame is never assumed empty.
   If a human verifies empty frames (`--verified id1,id2`), they are median-combined to reduce noise.
2. Still photos: every recording has a cloak-free still photo taken seconds before it. These are
   real captured backgrounds, saved at original resolution, but they are NOT pixel-aligned with
   the videos (different aspect ratio 3:4 vs 9:16, viewpoint and zoom). This is recorded explicitly.

Output: backgrounds/<bg>_still_reference.jpg, backgrounds/<bg>_video_median.jpg (only if verified),
        metadata/backgrounds.csv
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_logger, load_config, load_inventory, p, read_csv, write_csv  # noqa: E402

log = get_logger("backgrounds")


def exif_time(path: Path) -> str:
    try:
        ex = Image.open(path).getexif()
        v = ex.get(306) or ex.get_ifd(0x8769).get(36867)
        return str(v) if v else ""
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--green-thr", type=float, default=0.002)
    ap.add_argument("--verified", default="", help="comma-separated candidate image_ids verified as empty by a human")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = p(cfg, "backgrounds")
    out.mkdir(parents=True, exist_ok=True)
    cands = read_csv(p(cfg, "metadata") / "candidates.csv")
    verified = {x.strip() for x in a.verified.split(",") if x.strip()}
    rows = []
    for v in load_inventory(cfg):
        bg, vid = v["background_id"], v["video_id"]
        vc = [r for r in cands if r["video_id"] == vid]
        empty = [r for r in vc if float(r["green_frac"]) < a.green_thr]
        ver = [r for r in empty if r["image_id"] in verified]
        row = {"background_id": bg, "video_id": vid, "n_cloak_free_candidates_in_video": len(empty),
               "cloak_free_candidate_ids": ";".join(r["image_id"] for r in empty[:20])}
        if ver:
            cap = cv2.VideoCapture(v["path"])
            frames = []
            for r in ver:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame_number"]))
                ok, f = cap.read()
                if ok:
                    frames.append(f)
            cap.release()
            med = np.median(np.stack(frames), axis=0).astype(np.uint8)
            fp = out / f"{bg}_video_median.jpg"
            cv2.imwrite(str(fp), med, [cv2.IMWRITE_JPEG_QUALITY, 95])
            row.update(video_background=str(fp.name), video_background_frames=";".join(r["image_id"] for r in ver),
                       video_background_timestamps_s=";".join(r["timestamp_s"] for r in ver),
                       video_background_status="human-verified empty frames, median-combined")
        else:
            row.update(video_background="", video_background_status="MISSING: no verified empty frame in video")
        if v["paired_still"]:
            src = p(cfg, "source_dir") / v["paired_still"]
            dst = out / f"{bg}_still_reference.jpg"
            if not dst.exists():
                shutil.copy2(src, dst)  # byte-identical copy, original resolution
            im = cv2.imread(str(dst))
            sts = dt.datetime.strptime(v["paired_still"][:15], "%Y%m%d_%H%M%S")
            row.update(still_reference=dst.name, still_source=v["paired_still"],
                       still_resolution=f"{im.shape[1]}x{im.shape[0]}", still_captured_at=sts.isoformat(),
                       still_exif_time=exif_time(src), still_seconds_before_video=v["still_gap_s"],
                       still_alignment="NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)")
        rows.append(row)
        log.info("%s: %d cloak-free candidates in video; still=%s", bg, len(empty), row.get("still_reference"))
    write_csv(p(cfg, "metadata") / "backgrounds.csv", rows, list(rows[0].keys()) + [
        k for k in ("video_background_frames", "video_background_timestamps_s") if k not in rows[0]])


if __name__ == "__main__":
    main()
