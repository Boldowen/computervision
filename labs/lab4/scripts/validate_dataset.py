"""Phase 9 — automated dataset validation + representative contact sheets.

Checks (each reported PASS / FAIL / WARN with counts):
  pairing         every image has exactly one mask with the same stem, and vice versa
  readable        every image and mask decodes
  dims            image and mask have identical width/height
  mask_format     masks are single-channel (PIL mode 'L') PNG
  mask_values     mask pixel values are a subset of {0, 255}
  leakage_bg      no background_id appears in more than one split
  leakage_video   no source video appears in more than one split
  dup_across      no identical / near-identical image (pHash) across splits
  negatives       negative samples have all-zero masks (and whether a human verified them)
  status_sync     manifest status == annotation_status.csv; human statuses have a reviewer;
                  dataset mask == current review mask
  review_coverage fraction human-reviewed overall and in val/test (val/test must be 100% before
                  the dataset may be called fully verified)
Outputs: reports/validation_report.md, reports/validation_summary.json, reports/contact_sheets/split_*.jpg
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get_logger, load_config, p, read_csv  # noqa: E402

log = get_logger("validate")
HUMAN_OK = {"human_approved", "corrected"}


def contact_sheet(rows, out: Path, n: int, seed: int, title: str):
    rng = random.Random(seed)
    rows = rng.sample(rows, min(n, len(rows)))
    tiles = []
    tw = 180
    for r in rows:
        im = cv2.imread(str(ROOT / r["image_path"]), cv2.IMREAD_REDUCED_COLOR_4)
        m = cv2.imread(str(ROOT / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        th = int(im.shape[0] * tw / im.shape[1])
        im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
        ov = im.copy()
        ov[m > 0] = (ov[m > 0] * 0.45 + np.array([255, 0, 255]) * 0.55).astype(np.uint8)
        trip = np.hstack([im, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), ov])
        cv2.putText(trip, f"{r['image_id']} [{r['annotation_status']}]", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(trip, (3 * tw, 320)))
    cols = 3
    rws = [np.hstack(tiles[i : i + cols] + [np.full_like(tiles[0], 255)] * (cols - len(tiles[i : i + cols])))
           for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rws)
    head = np.full((40, sheet.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title + "   (image | mask | overlay)", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.imwrite(str(out), np.vstack([head, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sheet-n", type=int, default=18)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds, meta, rep = p(cfg, "dataset"), p(cfg, "metadata"), p(cfg, "reports")
    man = read_csv(meta / "dataset_manifest.csv")
    status = {s["image_id"]: s for s in read_csv(meta / "annotation_status.csv")}
    res: dict[str, dict] = {}

    def rec(name, ok, detail, warn=False):
        res[name] = {"result": "PASS" if ok else ("WARN" if warn else "FAIL"), "detail": detail}
        log.info("%-16s %s  %s", name, res[name]["result"], detail)

    # pairing (filesystem-level, independent of the manifest)
    pair_err = []
    for s in ("train", "val", "test"):
        imgs = {f.stem for f in (ds / s / "images").glob("*") if f.is_file()}
        msks = {f.stem for f in (ds / s / "masks").glob("*") if f.is_file()}
        allm = list((ds / s / "masks").glob("*"))
        if len(allm) != len(msks):
            pair_err.append(f"{s}: duplicate mask stems")
        pair_err += [f"{s}: image without mask {x}" for x in sorted(imgs - msks)]
        pair_err += [f"{s}: mask without image {x}" for x in sorted(msks - imgs)]
        if len(imgs) != sum(1 for r in man if r["split"] == s):
            pair_err.append(f"{s}: file count != manifest count")
    rec("pairing", not pair_err, f"{len(pair_err)} problems " + "; ".join(pair_err[:5]))

    bad_read, bad_dim, bad_fmt, bad_val, neg_bad, sync_bad = [], [], [], [], [], []
    hashes = []
    mdir = p(cfg, "review") / "masks"
    for r in tqdm(man, desc="validating"):
        ip, mp = ROOT / r["image_path"], ROOT / r["mask_path"]
        im = cv2.imread(str(ip), cv2.IMREAD_REDUCED_COLOR_4)
        try:
            pim = Image.open(ip)
            iw, ih = pim.size
            pm = Image.open(mp)
            mode, (mw, mh) = pm.mode, pm.size
            fmt = pm.format
        except Exception as e:
            bad_read.append(f"{r['image_id']}: {e}")
            continue
        m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if im is None or m is None:
            bad_read.append(r["image_id"])
            continue
        if (iw, ih) != (mw, mh):
            bad_dim.append(f"{r['image_id']} img {iw}x{ih} mask {mw}x{mh}")
        if mode != "L" or fmt != "PNG" or m.ndim != 2:
            bad_fmt.append(f"{r['image_id']} mode={mode} fmt={fmt}")
        vals = set(np.unique(m).tolist())
        if not vals <= {0, 255}:
            bad_val.append(f"{r['image_id']} values={sorted(vals)[:6]}")
        if r["sample_type"] == "negative_still" and m.max() != 0:
            neg_bad.append(r["image_id"])
        st = status.get(r["image_id"])
        if st is None or st["status"] != r["annotation_status"]:
            sync_bad.append(f"{r['image_id']}: manifest status out of date")
        elif st["status"] in HUMAN_OK | {"rejected"} and not st.get("reviewer"):
            sync_bad.append(f"{r['image_id']}: human status without reviewer")
        cur = cv2.imread(str(mdir / f"{r['image_id']}.png"), cv2.IMREAD_GRAYSCALE)
        if cur is None or cur.shape != m.shape or not np.array_equal(cur, m):
            sync_bad.append(f"{r['image_id']}: dataset mask differs from review/masks (re-run split_dataset.py)")
        hashes.append((r["image_id"], r["split"], imagehash.phash(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))))
    rec("readable", not bad_read, f"{len(bad_read)} unreadable {bad_read[:3]}")
    rec("dims", not bad_dim, f"{len(bad_dim)} mismatches {bad_dim[:3]}")
    rec("mask_format", not bad_fmt, f"{len(bad_fmt)} not single-channel PNG {bad_fmt[:3]}")
    rec("mask_values", not bad_val, f"{len(bad_val)} masks with values outside {{0,255}} {bad_val[:3]}")

    for key, name in (("background_id", "leakage_bg"), ("video_id", "leakage_video")):
        homes = defaultdict(set)
        for r in man:
            homes[r[key]].add(r["split"])
        leak = {k: sorted(v) for k, v in homes.items() if len(v) > 1}
        rec(name, not leak, f"{len(leak)} leaking {key}s {leak}")
    dup = []
    thr = cfg["filtering"]["phash_dup_distance"]
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if hashes[i][1] != hashes[j][1] and hashes[i][2] - hashes[j][2] <= thr:
                dup.append(f"{hashes[i][0]}~{hashes[j][0]}")
    rec("dup_across", not dup, f"{len(dup)} cross-split near-duplicates {dup[:3]}")
    negs = [r for r in man if r["sample_type"] == "negative_still"]
    neg_ver = [r for r in negs if r["annotation_status"] in HUMAN_OK]
    rec("negatives", not neg_bad, f"{len(negs)} negatives, {len(neg_bad)} with non-empty mask; "
        f"{len(neg_ver)}/{len(negs)} human-verified", warn=False)
    if not neg_bad and len(neg_ver) < len(negs):
        res["negatives"]["result"] = "WARN"
    rec("status_sync", not sync_bad, f"{len(sync_bad)} problems {sync_bad[:3]}")
    cov = {}
    for s in ("all", "train", "val", "test"):
        rs = [r for r in man if s == "all" or r["split"] == s]
        h = sum(1 for r in rs if r["annotation_status"] in HUMAN_OK)
        cov[s] = (h, len(rs))
    vt_done = all(cov[s][0] == cov[s][1] for s in ("val", "test"))
    rec("review_coverage", vt_done and cov["all"][0] == cov["all"][1],
        "; ".join(f"{s}: {h}/{n} human-reviewed" for s, (h, n) in cov.items()), warn=True)

    sheets = rep / "contact_sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val", "test"):
        rs = [r for r in man if r["split"] == s]
        if rs:
            contact_sheet(rs, sheets / f"split_{s}.jpg", a.sheet_n, cfg["seed"], f"{s}: {len(rs)} samples")

    hard_fail = [k for k, v in res.items() if v["result"] == "FAIL"]
    verdict = ("FAIL: " + ", ".join(hard_fail)) if hard_fail else (
        "STRUCTURALLY VALID — manual review incomplete, NOT fully verified" if res["review_coverage"]["result"] != "PASS"
        else "VALID and fully human-verified")
    counts = Counter(r["annotation_status"] for r in man)
    lines = ["# Dataset validation report", "", f"**Verdict:** {verdict}", "", "| check | result | detail |",
             "|---|---|---|"] + [f"| {k} | {v['result']} | {v['detail']} |" for k, v in res.items()]
    lines += ["", "Annotation status distribution: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))]
    (rep / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (rep / "validation_summary.json").write_text(json.dumps({"verdict": verdict, "checks": res,
                                                             "status_counts": counts}, indent=1))
    log.info("VERDICT: %s", verdict)
    sys.exit(1 if hard_fail else 0)


if __name__ == "__main__":
    main()
