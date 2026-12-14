"""Phase 7 — leakage-free split by recording environment, then materialise dataset/{train,val,test}.

Unit of splitting = background group (one background == one source video here; backgrounds that
may show the same physical room can be forced into one group via split.group_together).
Every image from a background (video frames AND its still negative) lands in the same split, so
adjacent frames, near-duplicates and the same source video never cross splits.

If split.test_backgrounds / split.val_backgrounds are given they are used as-is; otherwise all
assignments with the configured number of backgrounds per split are enumerated and the one closest
to the target image ratios is chosen (ties broken with the fixed seed).

Samples with status `rejected` are excluded. No augmentation happens here (augment only the
train split, only at training time).
"""
from __future__ import annotations

import argparse
import itertools
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get_logger, load_config, p, read_csv, seed_everything, write_csv  # noqa: E402

log = get_logger("split")
MANIFEST_FIELDS = [
    "image_id", "split", "sample_type", "is_positive", "background_id", "video_id", "source_video", "frame_number",
    "timestamp_s", "orig_width", "orig_height", "annotation_status", "annotation_method", "qa_flags", "fg_frac",
    "image_path", "mask_path", "split_seed",
]


def choose_split(counts: dict[str, int], groups: list[list[str]], sc: dict, seed: int):
    units = groups + [[b] for b in counts if not any(b in g for g in groups)]
    total = sum(counts.values())
    target = sc["ratios"]
    n_val, n_test = sc["n_val_backgrounds"], sc["n_test_backgrounds"]
    rng = random.Random(seed)
    best = []
    for test in itertools.chain.from_iterable(itertools.combinations(units, k) for k in range(1, n_test + 1)):
        tb = [b for u in test for b in u]
        if len(tb) != n_test or any(b in sc.get("force_train", []) for b in tb):
            continue
        rest = [u for u in units if u not in test]
        for val in itertools.chain.from_iterable(itertools.combinations(rest, k) for k in range(1, n_val + 1)):
            vb = [b for u in val for b in u]
            if len(vb) != n_val or any(b in sc.get("force_train", []) for b in vb):
                continue
            if any(b in vb for b in sc.get("force_test", [])) or not all(b in tb for b in sc.get("force_test", [])):
                continue
            nt, nv = sum(counts[b] for b in tb), sum(counts[b] for b in vb)
            err = (nt / total - target["test"]) ** 2 + (nv / total - target["val"]) ** 2
            best.append((round(err, 6), rng.random(), sorted(tb), sorted(vb)))
    best.sort()
    if not best:
        sys.exit("no valid split assignment satisfies the constraints")
    return best[0][2], best[0][3]


def place(src: Path, dst: Path, link: bool) -> None:
    if dst.exists():
        dst.unlink()
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed = cfg["seed"]
    seed_everything(seed)
    sc = cfg["split"]
    meta = p(cfg, "metadata")
    sel = {r["image_id"]: r for r in read_csv(meta / "selected_frames.csv")}
    status = {s["image_id"]: s for s in read_csv(meta / "annotation_status.csv")}
    items = [r for iid, r in sel.items() if iid in status and status[iid]["status"] != "rejected"]
    missing = [iid for iid in sel if iid not in status]
    if missing:
        log.warning("%d selected images have no annotation yet and are excluded", len(missing))
    counts = Counter(r["background_id"] for r in items)
    if sc.get("test_backgrounds") and sc.get("val_backgrounds"):
        test_b, val_b = sorted(sc["test_backgrounds"]), sorted(sc["val_backgrounds"])
    else:
        test_b, val_b = choose_split(dict(counts), sc.get("group_together", []), sc, seed)
    for g in sc.get("group_together", []):
        homes = {("test" if b in test_b else "val" if b in val_b else "train") for b in g}
        if len(homes) > 1:
            sys.exit(f"group {g} would be split across {homes}: fix split.* in config.yaml")
    split_of = {b: ("test" if b in test_b else "val" if b in val_b else "train") for b in counts}
    ds = p(cfg, "dataset")
    for s in ("train", "val", "test"):
        for sub in ("images", "masks"):
            d = ds / s / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    rows = []
    mdir = p(cfg, "review") / "masks"
    for r in items:
        iid, st = r["image_id"], status[r["image_id"]]
        s = split_of[r["background_id"]]
        src = Path(r["fullres_path"]) if Path(r["fullres_path"]).is_absolute() else ROOT / r["fullres_path"]
        img_dst = ds / s / "images" / f"{iid}.jpg"
        msk_dst = ds / s / "masks" / f"{iid}.png"
        # hardlink our own extracted frames (no extra disk). Still photos carry an EXIF rotation
        # (stored 4000x3000, displayed 3000x4000): bake the rotation into the pixels so every loader
        # (PIL, cv2, torchvision) sees the same 3000x4000 image as the mask. Originals stay untouched.
        if r["sample_type"] == "video_frame":
            place(src, img_dst, link=True)
        else:
            im = cv2.imread(str(src))  # cv2 applies EXIF orientation
            if img_dst.exists():
                img_dst.unlink()
            cv2.imwrite(str(img_dst), im, [cv2.IMWRITE_JPEG_QUALITY, 95])  # written without EXIF
        place(mdir / f"{iid}.png", msk_dst, link=False)
        m = cv2.imread(str(msk_dst), cv2.IMREAD_GRAYSCALE)
        fg = float((m > 127).mean()) if m is not None else -1
        rows.append({
            **{k: r.get(k, "") for k in MANIFEST_FIELDS}, "split": s, "is_positive": int(fg > 0),
            "annotation_status": st["status"], "annotation_method": st["method"], "qa_flags": st["qa_flags"],
            "fg_frac": round(fg, 5), "image_path": str(img_dst.relative_to(ROOT)),
            "mask_path": str(msk_dst.relative_to(ROOT)), "split_seed": seed,
        })
    rows.sort(key=lambda x: (x["split"], x["background_id"], x["image_id"]))
    write_csv(meta / "dataset_manifest.csv", rows, MANIFEST_FIELDS)
    tot = len(rows)
    for s in ("train", "val", "test"):
        n = sum(1 for x in rows if x["split"] == s)
        bgs = sorted({x["background_id"] for x in rows if x["split"] == s})
        log.info("%-5s %4d images (%.1f%%)  backgrounds=%s", s, n, 100 * n / max(tot, 1), bgs)


if __name__ == "__main__":
    main()
