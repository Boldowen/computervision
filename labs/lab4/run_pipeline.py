"""Run the dataset pipeline end-to-end (or a subset of stages). Every stage is resumable/idempotent.

  .venv/bin/python run_pipeline.py                     # all automatic stages
  .venv/bin/python run_pipeline.py --from split         # re-run split -> validate -> report (after review)
  .venv/bin/python run_pipeline.py --only pilot         # just the pilot comparison

Manual step (not run here): .venv/bin/streamlit run scripts/review_annotations.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
STAGES = [
    ("audit", ["scripts/audit_videos.py"]),
    ("candidates", ["scripts/extract_frames.py", "candidates"]),
    ("filter", ["scripts/filter_frames.py"]),
    ("fullres", ["scripts/extract_frames.py", "fullres"]),
    ("pilot", ["scripts/pilot_annotation.py"]),
    ("annotate", ["scripts/annotate_masks.py"]),
    ("backgrounds", ["scripts/extract_backgrounds.py"]),
    ("split", ["scripts/split_dataset.py"]),
    ("validate", ["scripts/validate_dataset.py"]),
    ("report", ["scripts/make_report.py"]),
]
NAMES = [s for s, _ in STAGES]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=NAMES, default="audit")
    ap.add_argument("--to", dest="end", choices=NAMES, default="report")
    ap.add_argument("--only", choices=NAMES)
    ap.add_argument("--skip-pilot", action="store_true", default=True, help="pilot is skipped unless --only pilot")
    a = ap.parse_args()
    run = [a.only] if a.only else NAMES[NAMES.index(a.start): NAMES.index(a.end) + 1]
    if not a.only and a.skip_pilot and "pilot" in run:
        run.remove("pilot")
    for name, cmd in STAGES:
        if name not in run:
            continue
        print(f"\n===== stage: {name} =====", flush=True)
        r = subprocess.run([PY, *cmd], cwd=ROOT)
        if r.returncode != 0:
            if name == "validate":
                print("validation reported FAIL checks — see reports/validation_report.md; continuing to report")
                continue
            sys.exit(f"stage {name} failed (exit {r.returncode}); fix and re-run with --from {name}")
    print("\nDone. Next manual step: .venv/bin/streamlit run scripts/review_annotations.py")


if __name__ == "__main__":
    main()
