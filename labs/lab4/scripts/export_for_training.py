"""Export a compact, training-ready copy of dataset/ (e.g. for upload to Google Drive / Colab).

Images are resized with INTER_AREA, masks with INTER_NEAREST (labels stay strictly {0,255}).
Aspect ratio is preserved (width = --width). The manifest (with split + annotation status) is included,
so the training code can e.g. train only on human-verified masks.

  .venv/bin/python scripts/export_for_training.py --width 720            # -> exports/cloak_dataset_720.zip
  .venv/bin/python scripts/export_for_training.py --width 720 --verified-only
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, p, read_csv, write_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--verified-only", action="store_true", help="only human_approved / corrected samples")
    a = ap.parse_args()
    cfg = load_config()
    man = read_csv(p(cfg, "metadata") / "dataset_manifest.csv")
    if a.verified_only:
        man = [r for r in man if r["annotation_status"] in ("human_approved", "corrected")]
    name = f"cloak_dataset_{a.width}" + ("_verified" if a.verified_only else "")
    out = ROOT / "exports" / name
    if out.exists():
        shutil.rmtree(out)
    rows = []
    for r in tqdm(man, desc="export"):
        im = cv2.imread(str(ROOT / r["image_path"]))
        m = cv2.imread(str(ROOT / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        h = int(round(im.shape[0] * a.width / im.shape[1]))
        im = cv2.resize(im, (a.width, h), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (a.width, h), interpolation=cv2.INTER_NEAREST)
        assert set(np.unique(m).tolist()) <= {0, 255}
        d = out / r["split"]
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "masks").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / "images" / f"{r['image_id']}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
        cv2.imwrite(str(d / "masks" / f"{r['image_id']}.png"), m)
        rows.append({**r, "image_path": f"{r['split']}/images/{r['image_id']}.jpg",
                     "mask_path": f"{r['split']}/masks/{r['image_id']}.png", "export_width": a.width})
    write_csv(out / "manifest.csv", rows)
    z = out.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:  # jpg/png are already compressed
        for f in sorted(out.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(out.parent))
    print(f"{len(rows)} samples -> {z} ({z.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
