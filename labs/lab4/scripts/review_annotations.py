"""Phase 5 — local annotation review & correction tool (Streamlit).

Run:   .venv/bin/streamlit run scripts/review_annotations.py
Opens in the browser at http://localhost:8501 (local only; nothing is uploaded anywhere).

Shows original image, binary mask, coloured overlay, source video / frame / timestamp, background,
split, QA + QC warnings. Actions:
  Approve            mask is correct          -> status human_approved
  Save correction    after brush / SAM edit   -> status corrected (previous mask backed up)
  Reject sample      unusable image / label   -> status rejected (excluded from the dataset)
  Reset to auto      restore the automatic mask into the editor
Editing:
  Brush              paint foreground (adds cloak) or background (erases) strokes
  Prompt points      click to add positive / negative SAM points (box kept), then Regenerate
Queue order: val/test samples first (they must be 100% verified), then needs_review, then the rest.
Every action is written immediately (atomic CSV write) + appended to review/review_log.csv, so
progress is never lost. Statuses are only set to human_* by an explicit click with a reviewer name.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cloak_seg import Prompts, overlay  # noqa: E402
from common import ROOT, load_config, p, read_csv, write_csv  # noqa: E402

STATUS_FIELDS = [
    "image_id", "sample_type", "background_id", "video_id", "frame_number", "timestamp_s", "status", "method",
    "sam_score", "iou_hsv", "area_frac", "n_components", "qa_flags", "qc_flags", "reviewer", "review_note",
    "updated_at",
]
DISP_W = 420  # display width per panel (images are 9:16 -> ~747 px tall)

st.set_page_config(page_title="Cloak mask review", layout="wide")
cfg = load_config()
META, RV = p(cfg, "metadata"), p(cfg, "review")
STATUS_CSV = META / "annotation_status.csv"
LOG_CSV = RV / "review_log.csv"


def annotate_running() -> bool:
    if (RV / ".annotate.lock").exists():
        return True
    # a python process whose own argv runs annotate_masks.py (pgrep -f would also match shells
    # whose command text merely mentions the file name)
    for cl in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = cl.read_bytes().split(b"\0")
        except OSError:
            continue
        if argv and b"python" in Path(argv[0].decode(errors="ignore")).name.encode() and \
                any(a.endswith(b"annotate_masks.py") for a in argv[1:3]):
            return True
    return False


@st.cache_data
def load_selected():
    return {r["image_id"]: r for r in read_csv(META / "selected_frames.csv")}


def load_status():
    return {s["image_id"]: s for s in read_csv(STATUS_CSV)}


def load_split():
    return {r["image_id"]: r["split"] for r in read_csv(META / "dataset_manifest.csv")}


@st.cache_data(max_entries=8)
def load_image(path: str):
    im = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)  # half-res is plenty for display
    full = Image.open(path).size
    return im, full


def img_path(r):
    fp = Path(r["fullres_path"])
    return str(fp if fp.is_absolute() else ROOT / fp)


@st.cache_resource
def get_sam():
    from cloak_seg import Sam2Segmenter

    sc = cfg["segmentation"]
    return Sam2Segmenter(ROOT / sc["sam2_checkpoint"], sc["sam2_config"], sc["threads"])


def save_status_row(iid: str, **upd):
    rows = load_status()  # re-read: never clobber other rows
    rows[iid].update(upd, updated_at=dt.datetime.now().isoformat(timespec="seconds"))
    write_csv(STATUS_CSV, list(rows.values()), STATUS_FIELDS)
    new = not LOG_CSV.exists()
    with open(LOG_CSV, "a", encoding="utf-8") as f:
        if new:
            f.write("time,image_id,status,reviewer,note\n")
        note = upd.get("review_note", "").replace(",", ";")
        f.write(f"{rows[iid]['updated_at']},{iid},{upd.get('status', '')},{upd.get('reviewer', '')},{note}\n")


def to_disp(a, w, h, nearest=False):
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


# ------------------------------------------------------------------------------------------ sidebar
sel = load_selected()
status = load_status()
split = load_split()
locked = annotate_running()

st.sidebar.title("Cloak mask review")
if locked:
    st.sidebar.error("annotate_masks.py is running — editing is disabled until it finishes (to avoid lost work).")
reviewer = st.sidebar.text_input("Reviewer name (required)", key="reviewer")
all_status = ["needs_review", "auto_generated", "human_approved", "corrected", "rejected"]
f_status = st.sidebar.multiselect("Status", all_status, default=["needs_review", "auto_generated"])
f_split = st.sidebar.multiselect("Split", ["val", "test", "train", "(none)"], default=[])
bgs = sorted({s["background_id"] for s in status.values()})
f_bg = st.sidebar.multiselect("Background", bgs, default=[])
flags_all = sorted({f for s in status.values() for f in s["qa_flags"].split(";") if f})
f_flag = st.sidebar.multiselect("QA flag (any of)", flags_all, default=[])

prio = {"val": 0, "test": 0, "train": 1}
queue = [
    s for s in status.values()
    if (not f_status or s["status"] in f_status)
    and (not f_split or split.get(s["image_id"], "(none)") in f_split)
    and (not f_bg or s["background_id"] in f_bg)
    and (not f_flag or any(f in s["qa_flags"].split(";") for f in f_flag))
]
TEMPORAL = {"area_jump", "possible_drift"}  # fire often on legitimate fast cloak motion -> lower priority


def severity(s):
    f = {x for x in s["qa_flags"].split(";") if x}
    if f - TEMPORAL:
        return 0  # SAM/colour disagreement, small/large/fragmented mask, empty, verify_empty …
    return 1 if f else 2


queue.sort(key=lambda s: (prio.get(split.get(s["image_id"]), 2), severity(s), s["image_id"]))
ids = [s["image_id"] for s in queue]

# progress summary
tot = len(status)
done = sum(1 for s in status.values() if s["status"] in ("human_approved", "corrected", "rejected"))
st.sidebar.progress(done / max(tot, 1), text=f"human-reviewed {done}/{tot}")
for sp in ("val", "test"):
    ss = [s for s in status.values() if split.get(s["image_id"]) == sp]
    if ss:
        d = sum(1 for s in ss if s["status"] in ("human_approved", "corrected", "rejected"))
        st.sidebar.caption(f"{sp}: {d}/{len(ss)} reviewed")
st.sidebar.caption(f"queue: {len(ids)} images")

if not ids:
    st.info("Queue is empty for the current filters.")
    st.stop()

if "idx" not in st.session_state:
    st.session_state.idx = 0
st.session_state.idx = min(st.session_state.idx, len(ids) - 1)
c1, c2, c3 = st.sidebar.columns(3)
if c1.button("◀ Prev"):
    st.session_state.idx = max(0, st.session_state.idx - 1)
if c2.button("Next ▶"):
    st.session_state.idx = min(len(ids) - 1, st.session_state.idx + 1)
jump = st.sidebar.selectbox("Jump to", ids, index=st.session_state.idx)
if jump != ids[st.session_state.idx]:
    st.session_state.idx = ids.index(jump)
iid = ids[st.session_state.idx]
srow, arow = sel[iid], status[iid]

# ----------------------------------------------------------------------------- per-image state
if st.session_state.get("cur") != iid:
    st.session_state.cur = iid
    m = cv2.imread(str(RV / "masks" / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
    st.session_state.work = m
    pj = RV / "prompts" / f"{iid}.json"
    st.session_state.prompts = Prompts.from_dict(json.loads(pj.read_text())) if pj.exists() else Prompts()
    st.session_state.dirty = False
    st.session_state.canvas_n = 0

im, (FW, FH) = load_image(img_path(srow))
work = st.session_state.work
DH = int(round(FH * DISP_W / FW))
disp = to_disp(im, DISP_W, DH)
mdisp = to_disp(work, DISP_W, DH, nearest=True)

st.subheader(f"{iid}  ·  {st.session_state.idx + 1}/{len(ids)}")
info = (f"**source** {srow['source_video']}  ·  **frame** {srow['frame_number'] or '—'}  ·  "
        f"**t** {srow['timestamp_s'] or '—'} s  ·  **bg** {srow['background_id']}  ·  **split** "
        f"{split.get(iid, '(not split yet)')}  ·  **type** {srow['sample_type']}  ·  **res** {FW}x{FH}")
st.markdown(info)
st.markdown(f"**status** `{arow['status']}`  ·  **method** {arow['method']}  ·  **SAM score** {arow['sam_score']}  ·  "
            f"**IoU vs colour prior** {arow['iou_hsv']}  ·  **area** {float(work.mean() / 255):.4f}  ·  "
            f"**reviewer** {arow.get('reviewer') or '—'}")
warn = [f for f in (arow["qa_flags"] + ";" + arow.get("qc_flags", "")).split(";") if f]
if warn:
    st.warning("Warnings: " + ", ".join(warn))
if st.session_state.dirty:
    st.info("Unsaved edits in the editor — click **Save correction** to keep them.")

mode = st.radio("Mode", ["View", "Brush", "Prompt points"], horizontal=True, disabled=locked)
cols = st.columns(3)
if mode == "View":
    cols[0].image(disp[..., ::-1], caption="original")
    cols[1].image(mdisp, caption="binary mask (white = cloak)")
    cols[2].image(overlay(disp, mdisp, (255, 0, 255), 0.5)[..., ::-1], caption="overlay")

elif mode == "Brush":
    bcol = st.columns([1, 1, 2])
    tool = bcol[0].radio("Brush", ["foreground (add cloak)", "background (erase)"])
    width = bcol[1].slider("Brush size", 2, 60, 14)
    color = "#00FF00" if tool.startswith("fore") else "#FF0000"
    try:
        from streamlit_drawable_canvas import st_canvas

        ov = overlay(disp, mdisp, (255, 0, 255), 0.45)[..., ::-1]
        res = st_canvas(fill_color="rgba(0,0,0,0)", stroke_width=width, stroke_color=color,
                        background_image=Image.fromarray(ov), height=DH, width=DISP_W, drawing_mode="freedraw",
                        key=f"canvas_{iid}_{st.session_state.canvas_n}")
        if st.button("Apply strokes", disabled=locked) and res.image_data is not None:
            rgba = res.image_data
            a = rgba[..., 3] > 0
            add = a & (rgba[..., 1] > 128) & (rgba[..., 0] < 128)
            rem = a & (rgba[..., 0] > 128) & (rgba[..., 1] < 128)
            up = lambda b: cv2.resize(b.astype(np.uint8), (FW, FH), interpolation=cv2.INTER_NEAREST) > 0  # noqa: E731
            w = work.copy()
            w[up(add)] = 255
            w[up(rem)] = 0
            st.session_state.work, st.session_state.dirty = w, True
            st.session_state.canvas_n += 1
            st.rerun()
    except Exception as e:  # canvas component incompatible -> click brush fallback
        from streamlit_image_coordinates import streamlit_image_coordinates

        st.caption(f"(freehand canvas unavailable: {type(e).__name__}; click to paint discs instead)")
        ov = overlay(disp, mdisp, (255, 0, 255), 0.45)[..., ::-1]
        c = streamlit_image_coordinates(Image.fromarray(ov), key=f"brush_{iid}_{st.session_state.canvas_n}")
        if c and not locked:
            s = FW / DISP_W
            w = work.copy()
            cv2.circle(w, (int(c["x"] * s), int(c["y"] * s)), int(width * s / 2), 255 if color == "#00FF00" else 0, -1)
            st.session_state.work, st.session_state.dirty = w, True
            st.session_state.canvas_n += 1
            st.rerun()
    cols2 = st.columns(2)
    cols2[0].image(to_disp(st.session_state.work, DISP_W, DH, nearest=True), caption="edited mask")

elif mode == "Prompt points":
    from streamlit_image_coordinates import streamlit_image_coordinates

    pr: Prompts = st.session_state.prompts
    pc = st.columns([1, 1, 1, 1])
    lab = pc[0].radio("Click adds", ["positive (cloak)", "negative (not cloak)"])
    if pc[1].button("Remove last point"):
        target = pr.neg if lab.startswith("neg") else pr.pos  # last point of the selected kind
        if target:
            target.pop()
    if pc[2].button("Clear points"):
        pr.pos, pr.neg = [], []
    use_box = pc[3].checkbox("keep box prompt", value=pr.box is not None)
    s = DISP_W / FW
    ov = overlay(disp, mdisp, (255, 0, 255), 0.4, prompts=pr, scale=s)[..., ::-1]
    c = streamlit_image_coordinates(Image.fromarray(ov), key=f"pts_{iid}_{len(pr.pos)}_{len(pr.neg)}")
    if c and not locked:
        pt = [c["x"] / s, c["y"] / s]
        (pr.neg if lab.startswith("neg") else pr.pos).append(pt)
        st.rerun()
    st.caption(f"{len(pr.pos)} positive, {len(pr.neg)} negative points; box={'yes' if use_box and pr.box else 'no'}")
    if st.button("Regenerate mask with SAM 2.1", disabled=locked or not (pr.pos or (use_box and pr.box))):
        from annotate_masks import annotate_one

        with st.spinner("Running SAM 2.1 on CPU (~3–5 s)…"):
            p2 = Prompts(pr.box if use_box else None, pr.pos, pr.neg)
            m, inf, _ = annotate_one(srow, get_sam(), cfg, prompts_override=p2)
        st.session_state.work, st.session_state.dirty = m, True
        st.session_state.prompts = p2
        st.rerun()
    cols2 = st.columns(2)
    cols2[0].image(to_disp(st.session_state.work, DISP_W, DH, nearest=True), caption="current editor mask")

# ---------------------------------------------------------------------------------------- actions
st.divider()
note = st.text_input("Note (optional)", key=f"note_{iid}")
a1, a2, a3, a4 = st.columns(4)
need_name = not reviewer.strip()
if need_name:
    st.caption("Enter a reviewer name in the sidebar to enable approve / correct / reject.")
dis = locked or need_name


def advance():
    st.session_state.idx = min(len(ids) - 1, st.session_state.idx + 1)
    st.session_state.cur = None


if a1.button("✅ Approve (mask is correct)", disabled=dis or st.session_state.dirty, type="primary"):
    save_status_row(iid, status="human_approved", reviewer=reviewer.strip(), review_note=note)
    advance()
    st.rerun()
if a2.button("💾 Save correction", disabled=dis or not st.session_state.dirty):
    hist = RV / "masks_history"
    hist.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    shutil.copy2(RV / "masks" / f"{iid}.png", hist / f"{iid}__{stamp}.png")
    w = np.where(st.session_state.work > 127, 255, 0).astype(np.uint8)
    cv2.imwrite(str(RV / "masks" / f"{iid}.png"), w)
    (RV / "prompts" / f"{iid}.json").write_text(json.dumps({**st.session_state.prompts.to_dict(),
                                                           "edited_by": reviewer.strip(), "edited_at": stamp}, indent=1))
    save_status_row(iid, status="corrected", reviewer=reviewer.strip(), review_note=note,
                    area_frac=round(float((w > 0).mean()), 5), method=arow["method"] + "+human_edit")
    advance()
    st.rerun()
if a3.button("❌ Reject sample", disabled=dis):
    save_status_row(iid, status="rejected", reviewer=reviewer.strip(), review_note=note or "rejected in review")
    advance()
    st.rerun()
if a4.button("↩ Reset editor to auto mask", disabled=locked):
    st.session_state.work = cv2.imread(str(RV / "masks_auto" / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
    st.session_state.dirty = True
    st.rerun()
