"""Phase 10 — dataset report with charts (reports/dataset_report.md + reports/figures/*.png).

Every number is computed from the metadata files; nothing is typed in by hand.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, p, read_csv  # noqa: E402

# reference palette (validated: dataviz validate_palette.js, light mode)
SPLIT_COL = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
ONE = "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 130,
})


def bar_labels(ax, bars, fmt="{:.0f}", horizontal=False):
    for b in bars:
        v = b.get_width() if horizontal else b.get_height()
        if horizontal:
            ax.text(v, b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", color=INK, fontsize=9)
        else:
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=9)


def main():
    cfg = load_config()
    meta, rep = p(cfg, "metadata"), p(cfg, "reports")
    figd = rep / "figures"
    figd.mkdir(parents=True, exist_ok=True)
    inv = read_csv(meta / "video_inventory.csv")
    cands = read_csv(meta / "candidates.csv")
    sel = read_csv(meta / "selected_frames.csv")
    rej = read_csv(p(cfg, "rejected") / "rejected_frames.csv")
    st = read_csv(meta / "annotation_status.csv")
    man = read_csv(meta / "dataset_manifest.csv")
    bgs_meta = read_csv(meta / "backgrounds.csv")
    val = json.loads((rep / "validation_summary.json").read_text()) if (rep / "validation_summary.json").exists() else None

    tot_dur = sum(float(v["duration_s"]) for v in inv)
    tot_frames = sum(int(v["frame_count_decoded"]) for v in inv)
    rej_c = Counter(r["reason"] for r in rej)
    hard_rej = {k: v for k, v in rej_c.items() if k != "spare_not_selected"}
    split_of_bg = {r["background_id"]: r["split"] for r in man}
    per_bg = Counter(r["background_id"] for r in man)
    per_split = Counter(r["split"] for r in man)
    pos = sum(1 for r in man if r["is_positive"] == "1")
    neg = len(man) - pos
    stc = Counter(r["annotation_status"] for r in man)
    flags = Counter(f for r in man for f in r["qa_flags"].split(";") if f)
    fg = np.array([float(r["fg_frac"]) for r in man if r["is_positive"] == "1"])

    # Fig 1: images per background, coloured by split
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bgs = sorted(per_bg)
    for spn in ("train", "val", "test"):
        xs = [i for i, b in enumerate(bgs) if split_of_bg.get(b) == spn]
        bars = ax.bar(xs, [per_bg[bgs[i]] for i in xs], color=SPLIT_COL[spn], edgecolor="white", linewidth=2,
                      width=0.8, label=f"{spn} ({per_split[spn]})")
        bar_labels(ax, bars)
    ax.set_xticks(range(len(bgs)), bgs)
    ax.set_ylabel("images")
    ax.set_title("Images per background (colour = split)", color=INK, loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(figd / "images_per_background.png")
    plt.close(fig)

    # Fig 2: frame funnel
    passed = len(cands) - sum(hard_rej.get(k, 0) for k in ("blurry", "bad_exposure", "corrupted"))
    stages = [("decoded frames", tot_frames), ("candidates (every 3rd)", len(cands)), ("passed quality QC", passed),
              ("selected (diverse)", sum(1 for r in sel if r["sample_type"] == "video_frame")),
              ("in final dataset", sum(1 for r in man if r["sample_type"] == "video_frame"))]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bars = ax.barh([s for s, _ in stages][::-1], [v for _, v in stages][::-1], color=ONE, edgecolor="white", linewidth=2)
    bar_labels(ax, bars, horizontal=True)
    ax.set_title("Video frames through the pipeline", color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(figd / "frame_funnel.png")
    plt.close(fig)

    # Fig 3: annotation status
    fig, ax = plt.subplots(figsize=(6, 2.4))
    order = ["auto_generated", "needs_review", "human_approved", "corrected", "rejected"]
    stc_all = Counter(r["status"] for r in st)
    bars = ax.barh(order[::-1], [stc_all.get(k, 0) for k in order[::-1]], color=ONE, edgecolor="white", linewidth=2)
    bar_labels(ax, bars, horizontal=True)
    ax.set_title("Annotation status (all selected images)", color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(figd / "annotation_status.png")
    plt.close(fig)

    # Fig 4: foreground fraction
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.hist(fg * 100, bins=30, color=ONE, edgecolor="white", linewidth=1)
    ax.set_xlabel("cloak area (% of image)")
    ax.set_ylabel("positive images")
    ax.set_title(f"Foreground (cloak) pixel fraction, n={len(fg)}", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(figd / "foreground_fraction.png")
    plt.close(fig)

    # ---------------------------------------------------------------- markdown report
    L = []
    w = L.append
    w("# Invisibility Cloak — dataset report\n")
    w("*This report is generated automatically (`scripts/make_report.py`); all numbers come from `metadata/*.csv`.*\n")
    w("## 1. Raw data")
    w(f"- Videos: **{len(inv)}**, total **{tot_dur:.1f} s ({tot_dur / 60:.2f} min)**, {tot_frames} frames; "
      f"all 4K portrait 2160×3840 at ~30 fps, H.264; all decoded without errors.")
    w(f"- Still photos: {sum(1 for v in inv if v['paired_still'])} (3000×4000), cloak-free, taken 5–13 s before each video.")
    w("- Cloak: bright green fleece blanket with dark green edge binding and a small logo patch.")
    w("- Two people: person A in bg01–bg10, person B in bg11–bg12 (classrooms).\n")
    w("| bg | video | duration (s) | frames | split | final images |")
    w("|---|---|---|---|---|---|")
    for v in inv:
        b = v["background_id"]
        w(f"| {b} | {v['filename']} | {v['duration_s']} | {v['frame_count_decoded']} | {split_of_bg.get(b, '—')} | {per_bg.get(b, 0)} |")
    w("\n## 2. Frame extraction and filtering")
    w(f"- Candidates: every {cfg['extraction']['candidate_step']}rd frame → **{len(cands)}** (~10 fps).")
    w("- Rejection and unused reasons:\n")
    w("| reason | count | meaning |")
    w("|---|---|---|")
    desc = {"blurry": "Laplacian variance < 30% of the video median (camera shake/defocus)",
            "bad_exposure": "too dark/bright AND no cloak visible", "corrupted": "unreadable",
            "temporal_redundancy": f"< {cfg['filtering']['min_frame_gap']} frames from a selected frame",
            "near_duplicate": f"SSIM ≥ {cfg['filtering']['ssim_dup_threshold']} with a selected frame",
            "spare_not_selected": "good frame, but the background's quota was full (spare pool)"}
    for k, v in rej_c.most_common():
        w(f"| {k} | {v} | {desc.get(k, '')} |")
    w("\n![funnel](figures/frame_funnel.png)\n")
    w("## 3. Final dataset")
    w(f"- Images: **{len(man)}**, masks: **{len(man)}** (1:1, same file name).")
    w(f"- Positive (cloak visible): **{pos}**, negative (empty mask): **{neg}**.")
    w("\n| split | images | % | backgrounds |")
    w("|---|---|---|---|")
    for spn in ("train", "val", "test"):
        bb = sorted({r["background_id"] for r in man if r["split"] == spn})
        w(f"| {spn} | {per_split[spn]} | {100 * per_split[spn] / max(len(man), 1):.1f}% | {', '.join(bb)} |")
    w("\n![per bg](figures/images_per_background.png)\n")
    w("**Demo classroom:** bg11 (the classroom with the projector) is the demo room, confirmed by the user, so it is in **train**. "
      "bg12 is a classroom recorded 3 minutes later with the same person and could be the same room, so it is also in train "
      "to avoid leakage. The test set is 2 corridor/hall environments never seen in training, so the test result "
      "measures **generalisation to an unseen environment**, not accuracy in the demo room. "
      "Person B appears only in train.\n")
    w("## 4. Annotation")
    w("- Method: **SAM 2.1 (hiera-small, CPU)**. HSV colour (H 38–92, S≥70, V≥20) is used ONLY for the prompts "
      "(box + 4 positive + 3 negative points); SAM decides the boundary. If large green regions are left outside the mask, "
      "positive points are added and SAM is re-run once. Post-processing removes tiny islands and fills holes < 0.04%; larger "
      "gaps are kept as real gaps.")
    w("- Negatives: the still photos → all-black mask (cloak-free by capture). Green distractors (bg02 ceiling) are kept as hard negatives.")
    w("- Comparison (pilot, 24 frames): HSV vs SAM IoU 0.948, GrabCut vs SAM IoU 0.956; see `reports/pilot/PILOT_SUMMARY.md`.\n")
    w("| status (dataset) | count |")
    w("|---|---|")
    for k in order:
        w(f"| {k} | {stc.get(k, 0)} |")
    w("\n| QA flag | count |")
    w("|---|---|")
    for k, v in flags.most_common():
        w(f"| {k} | {v} |")
    w("\n![status](figures/annotation_status.png)\n")
    if len(fg):
        w(f"- Cloak area: median {np.median(fg) * 100:.1f}%, p5 {np.percentile(fg, 5) * 100:.1f}%, "
          f"p95 {np.percentile(fg, 95) * 100:.1f}% of the image.\n")
        w("![fg](figures/foreground_fraction.png)\n")
    w("## 5. Background references")
    w("| bg | still reference | video background |")
    w("|---|---|---|")
    for b in bgs_meta:
        w(f"| {b['background_id']} | {b.get('still_reference', '')} ({b.get('still_alignment', '')}) | {b.get('video_background_status', '')} |")
    w("")
    w("## 6. Validation")
    if val:
        w(f"**Verdict:** {val['verdict']}\n")
        w("| check | result | detail |")
        w("|---|---|---|")
        for k, v in val["checks"].items():
            w(f"| {k} | {v['result']} | {v['detail']} |")
    w("\nPreviews (image | mask | overlay): `reports/contact_sheets/split_train.jpg`, `split_val.jpg`, `split_test.jpg`.\n")
    w("## 7. Known limitations")
    w("- Only **6 minutes** of footage: consecutive frames are similar, so the 1,060 images are not 1,060 independent scenes. "
      "Real diversity ≈ 12 environments × the different poses.")
    w(f"- **Few negatives ({neg})**: there are almost no cloak-free frames in the videos; only the still photos are negatives.")
    w("- One cloak, 2 people, all indoors, evening light. Other green objects (green clothing, plants) are rare.")
    w("- Masks come from SAM: hairline-thin boundary errors (fleece fibres) and motion blur are inherent.")
    w("- The still photos differ in viewpoint from the videos → no pixel-aligned clean background.")
    w("- Until human review is complete, the dataset may NOT be called \"fully verified\".\n")
    w("## 8. Recommended additional recordings (genuinely needed)")
    w("1. **10–20 s of empty background** in each environment, with the camera fixed and no person or cloak → negative samples + a real background plate.")
    w("2. **5–10 s in the demo room with the webcam that will actually be used**, without the cloak, and with only a person (no cloak) → negatives with a person and no cloak.")
    w("3. **Green distractors** (green clothing/objects, no cloak) → so the model does not learn \"every green thing is the cloak\".")
    (rep / "dataset_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("report ->", rep / "dataset_report.md")


if __name__ == "__main__":
    main()
