"""Phase 1 — system and data audit.

* Reports OS / Python / CPU / RAM / GPU / disk / packages.
* Finds every video and still image in the source folder (recursively).
* Probes each video (resolution, FPS, frame count, duration, codec, orientation)
  and verifies that it decodes end-to-end (grab every frame, decode samples).
* Pairs each video with the still photo taken just before it (candidate clean background).
* Assigns deterministic background IDs (bg01..bgNN, ordered by recording time).
* Writes metadata/video_inventory.csv, reports/audit_report.md and contact sheets.

Originals are opened read-only and never modified.
"""
from __future__ import annotations

import argparse
import datetime as dt
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get_logger, load_config, p, write_csv  # noqa: E402

log = get_logger("audit")
TS_RE = re.compile(r"(\d{8})_(\d{6})")


def parse_ts(name: str) -> dt.datetime | None:
    m = TS_RE.search(name)
    if not m:
        return None
    return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"<error: {e}>"


def system_info() -> dict:
    info = {
        "os": sh("grep PRETTY_NAME /etc/os-release | cut -d= -f2").strip('"') or platform.platform(),
        "kernel": platform.release(),
        "python": sys.version.split()[0],
        "cpu": sh("lscpu | grep 'Model name' | sed 's/.*: *//'"),
        "cpu_cores": sh("nproc"),
        "ram": sh("free -h | awk '/Mem:/{print $2\" total, \"$7\" available\"}'"),
        "gpu": sh("lspci | grep -iE 'vga|3d|display' | sed 's/^[^ ]* //'"),
        "nvidia_smi": "present" if shutil.which("nvidia-smi") else "not found",
        "ffmpeg": "present" if shutil.which("ffmpeg") else "not found",
        "disk_free": sh(f"df -h '{ROOT}' | tail -1 | awk '{{print $4\" free of \"$2}}'"),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }
    try:
        import torch  # noqa: F401

        info["torch"] = torch.__version__
        info["cuda"] = str(torch.cuda.is_available())
    except ImportError:
        info["torch"] = "not installed"
        info["cuda"] = "unavailable (no NVIDIA GPU / torch)"
    return info


def fourcc_str(v: float) -> str:
    v = int(v)
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")


def probe_video(path: Path, n_samples: int, full_check: bool) -> tuple[dict, list[np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    row = {"filename": path.name, "path": str(path), "size_mb": round(path.stat().st_size / 2**20, 1)}
    if not cap.isOpened():
        row.update(status="CANNOT_OPEN")
        return row, []
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    row.update(
        fps=round(fps, 3),
        frame_count_meta=n_meta,
        codec=fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)),
        orientation_meta=int(cap.get(cv2.CAP_PROP_ORIENTATION_META)),
    )
    # sample frames evenly; record decoded (orientation-corrected) resolution
    samples, bad = [], 0
    idxs = np.linspace(0, max(n_meta - 2, 0), n_samples).astype(int)
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok or fr is None:
            bad += 1
            continue
        samples.append((int(i), fr))
    if samples:
        h, w = samples[0][1].shape[:2]
        row.update(width=w, height=h)
    n_real = n_meta
    if full_check:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        n_real = 0
        while cap.grab():
            n_real += 1
    cap.release()
    row.update(
        frame_count_decoded=n_real,
        duration_s=round(n_real / fps, 2) if fps else 0,
        sample_decode_failures=bad,
        status="OK" if bad == 0 and abs(n_real - n_meta) <= 2 else "WARN",
    )
    return row, samples


def contact_sheet(samples, title: str, out: Path, thumb_w: int, fps: float) -> None:
    thumbs = []
    for idx, fr in samples:
        h, w = fr.shape[:2]
        t = cv2.resize(fr, (thumb_w, int(h * thumb_w / w)), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"f{idx} t={idx / fps:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(t, f"f{idx} t={idx / fps:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        thumbs.append(t)
    cols = 6
    th, tw = thumbs[0].shape[:2]
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * th + 40, cols * tw, 3), 255, np.uint8)
    for k, t in enumerate(thumbs):
        r, c = divmod(k, cols)
        t = cv2.resize(t, (tw, th))
        sheet[40 + r * th : 40 + (r + 1) * th, c * tw : (c + 1) * tw] = t
    cv2.putText(sheet, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-full-check", action="store_true", help="skip end-to-end frame grab check")
    args = ap.parse_args()
    cfg = load_config(args.config)
    acfg = cfg["audit"]
    src = p(cfg, "source_dir")
    meta, reports, raw = p(cfg, "metadata"), p(cfg, "reports"), p(cfg, "raw_videos")
    for d in (meta, reports, raw):
        d.mkdir(parents=True, exist_ok=True)

    sysinfo = system_info()
    for k, v in sysinfo.items():
        log.info("%-12s %s", k, v)

    videos = sorted(f for f in src.rglob("*") if f.suffix.lower() in acfg["video_exts"])
    stills = sorted(f for f in src.rglob("*") if f.suffix.lower() in acfg["image_exts"])
    log.info("Found %d videos and %d still images in %s", len(videos), len(stills), src)
    videos.sort(key=lambda f: (parse_ts(f.name) or dt.datetime.min, f.name))

    rows = []
    for k, v in enumerate(tqdm(videos, desc="probing videos"), start=1):
        row, samples = probe_video(v, acfg["contact_sheet_frames"], not args.no_full_check)
        vts = parse_ts(v.name)
        # pair with the nearest still photo taken BEFORE the video (<= 5 min earlier)
        best = None
        for s in stills:
            sts = parse_ts(s.name)
            if vts and sts and dt.timedelta(0) <= vts - sts <= dt.timedelta(minutes=5):
                if best is None or sts > parse_ts(best.name):
                    best = s
        bg_id = f"bg{k:02d}"
        vid_id = f"video{k:02d}"
        row.update(
            background_id=bg_id,
            video_id=vid_id,
            recorded_at=vts.isoformat() if vts else "",
            paired_still=best.name if best else "",
            still_gap_s=int((vts - parse_ts(best.name)).total_seconds()) if best else "",
        )
        if best is not None:
            im = cv2.imread(str(best))
            row["still_resolution"] = f"{im.shape[1]}x{im.shape[0]}" if im is not None else "UNREADABLE"
        # read-only symlink into raw_videos/ (no copy: disk space is limited)
        link = raw / v.name
        if not link.exists():
            link.symlink_to(v)
        rows.append(row)
        if samples:
            contact_sheet(
                samples,
                f"{bg_id} {vid_id} {v.name} {row.get('width')}x{row.get('height')} {row['fps']}fps {row['duration_s']}s",
                reports / "contact_sheets" / f"{bg_id}_{vid_id}.jpg",
                acfg["contact_sheet_thumb_width"],
                row["fps"] or 30,
            )
        if best is not None:
            im = cv2.imread(str(best))
            if im is not None:
                sm = cv2.resize(im, (960, int(im.shape[0] * 960 / im.shape[1])), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(reports / "contact_sheets" / f"{bg_id}_still.jpg"), sm)
        log.info("%s %s %s", bg_id, v.name, {k2: row.get(k2) for k2 in ("width", "height", "fps", "duration_s", "status")})

    fields = [
        "background_id", "video_id", "filename", "size_mb", "width", "height", "fps", "frame_count_meta",
        "frame_count_decoded", "duration_s", "codec", "orientation_meta", "sample_decode_failures", "status",
        "recorded_at", "paired_still", "still_gap_s", "still_resolution", "path",
    ]
    write_csv(meta / "video_inventory.csv", rows, fields)

    total_s = sum(float(r.get("duration_s") or 0) for r in rows)
    lines = ["# Data audit report (Phase 1)", "", "## System", ""]
    lines += [f"- **{k}**: {v}" for k, v in sysinfo.items()]
    lines += ["", "## Videos", "", f"- Videos: {len(rows)}; total size {sum(r['size_mb'] for r in rows) / 1024:.2f} GiB",
              f"- Total duration: {total_s:.1f} s ({total_s / 60:.2f} min)", f"- Still photos: {len(stills)}", "",
              "| bg | file | res | fps | frames | dur (s) | status | paired still (gap) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['background_id']} | {r['filename']} | {r.get('width')}x{r.get('height')} | {r.get('fps')} | "
                     f"{r.get('frame_count_decoded')} | {r.get('duration_s')} | {r.get('status')} | "
                     f"{r.get('paired_still')} ({r.get('still_gap_s')}s) |")
    (reports / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Total duration %.1fs (%.2f min). Inventory -> %s", total_s, total_s / 60, meta / "video_inventory.csv")


if __name__ == "__main__":
    main()
