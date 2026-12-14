"""Real-time AI Invisibility Cloak — webcam demo (U-Net ONNX on CPU).

    python demo/invisibility_cloak.py --model outputs/cloak_unet.onnx
    python demo/invisibility_cloak.py --model outputs/cloak_unet.onnx --source 1          # another camera
    python demo/invisibility_cloak.py --model ... --source video.mp4 --no-display --save out.mp4   # offline

How it works
  1. Background: at start (and whenever you press B) the program counts down, then records ~1 s of
     frames and stores their per-pixel MEDIAN as the clean background. Step out of the frame and keep
     the camera still (tripod / laptop on a table) — the effect only works with a static camera.
  2. Every frame: the U-Net predicts P(cloak) per pixel (small input for speed) -> upsampled ->
     temporal smoothing (EMA) -> threshold -> small morphological clean-up -> feathered alpha.
  3. Composite: output = frame * (1 - alpha) + background * alpha.

Keys
  Q / Esc  quit                  B  re-capture background         M  view: effect / mask / side-by-side
  H        U-Net <-> classic HSV colour threshold (for comparison)    E  edge recovery on/off
  + / -    threshold up / down   S  save screenshot                F  toggle FPS / info overlay
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HSV_LO, HSV_HI = np.array([38, 70, 20], np.uint8), np.array([92, 255, 255], np.uint8)  # from config.yaml


# ------------------------------------------------------------------------------------- capture
class Camera:
    """Grabs frames on a background thread so slow inference never makes the camera buffer lag."""

    def __init__(self, source, width: int, height: int):
        self.cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video source {source!r}")
        self.live = str(source).isdigit()
        if self.live:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.ok, self.lock = None, True, threading.Lock()
        if self.live:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.ok:
            ok, f = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, f

    def read(self):
        if not self.live:  # files: read sequentially, never drop frames
            return self.cap.read()
        while self.frame is None and self.ok:
            time.sleep(0.005)
        with self.lock:
            return self.ok, None if self.frame is None else self.frame.copy()

    def release(self):
        self.ok = False
        self.cap.release()


# --------------------------------------------------------------------------------------- model
class CloakSegmenter:
    def __init__(self, model_path: str, prep_path: str | None, infer_width: int, threads: int):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        prep = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "threshold": 0.5}
        pp = Path(prep_path) if prep_path else Path(model_path).with_name("preprocessing.json")
        if pp.exists():
            prep.update(json.loads(pp.read_text()))
        self.mean = np.array(prep["mean"], np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(prep["std"], np.float32).reshape(1, 3, 1, 1)
        self.threshold = float(prep["threshold"])
        self.infer_width = infer_width

    def prob(self, bgr: np.ndarray, out_size: tuple[int, int] | None = None) -> np.ndarray:
        """P(cloak) (float32 0..1) at out_size=(w, h), default the frame resolution."""
        h, w = bgr.shape[:2]
        iw = self.infer_width // 32 * 32
        ih = int(round(h * iw / w))
        small = cv2.resize(bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        ph = (-ih) % 32
        small = cv2.copyMakeBorder(small, 0, ph, 0, 0, cv2.BORDER_REFLECT)
        x = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        x = (x - self.mean) / self.std
        logits = self.sess.run(None, {self.inp: x})[0][0, 0, :ih, :]
        p = 1.0 / (1.0 + np.exp(-logits))
        return cv2.resize(p, out_size or (w, h), interpolation=cv2.INTER_LINEAR)


def hsv_prob(bgr: np.ndarray) -> np.ndarray:
    m = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), HSV_LO, HSV_HI)
    return (m > 0).astype(np.float32)


# ------------------------------------------------------------------------------------ helpers
def capture_background(cam: Camera, seconds_wait: float, n_frames: int, show) -> np.ndarray:
    t_end = time.time() + seconds_wait
    while cam.live and time.time() < t_end:
        ok, f = cam.read()
        if not ok:
            break
        msg = f"Step OUT of the frame - background in {t_end - time.time():.1f}s"
        show(banner(f, msg, (0, 200, 255)))
    frames = []
    while len(frames) < n_frames:
        ok, f = cam.read()
        if not ok:
            break
        frames.append(f)
        show(banner(f, f"Capturing background {len(frames)}/{n_frames} - stay out", (0, 0, 255)))
        if cam.live:
            time.sleep(0.03)
    if not frames:
        raise SystemExit("no frames for background")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)  # median removes noise / passers-by


def banner(img, text, color=(255, 255, 255)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 42), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return out


def refine(prob_s: np.ndarray, thr: float, kernel: np.ndarray, feather: int, grow: np.ndarray | None = None,
           frame: np.ndarray | None = None, band: np.ndarray | None = None) -> np.ndarray:
    """threshold -> open/close -> [edge recovery] -> slight dilation -> feathered alpha 0..1

    edge recovery: green (HSV) pixels in a thin band AROUND the U-Net mask are added. The U-Net decides
    WHERE the cloak is; colour only cleans up its edge (dark hem, motion blur). Green objects away from
    the cloak are never touched because they lie outside the band."""
    m = (prob_s >= thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    if frame is not None and band is not None and m.any():
        near = cv2.dilate(m, band)
        m |= near & (hsv_prob(frame) > 0).astype(np.uint8)
    m = cv2.dilate(m, kernel if grow is None else grow)
    a = m.astype(np.float32)
    if feather > 0:
        # feather OUTWARD only: alpha stays 1 everywhere inside the grown mask (no half-transparent green edge)
        a = np.maximum(a, cv2.GaussianBlur(a, (feather | 1, feather | 1), 0))
    return a


# --------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="cloak_unet.onnx from the Colab notebook")
    ap.add_argument("--prep", default=None, help="preprocessing.json (default: next to the model)")
    ap.add_argument("--source", default="0", help="camera index (0, 1, ...) or a video file")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--infer-width", type=int, default=384, help="model input width (speed vs quality)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ema", type=float, default=0.6, help="temporal smoothing weight of the new frame (1 = off)")
    ap.add_argument("--feather", type=int, default=15, help="edge softness in pixels")
    ap.add_argument("--grow", type=float, default=1.2, help="mask growth, %% of frame width (hides green edge fringe)")
    ap.add_argument("--bg-wait", type=float, default=3.0, help="seconds to step out before background capture")
    ap.add_argument("--bg-frames", type=int, default=30)
    ap.add_argument("--background", default=None, help="use this image as background instead of capturing")
    ap.add_argument("--work-width", type=int, default=640, help="resolution for mask post-processing")
    ap.add_argument("--edge-band", type=float, default=3.0, help="edge recovery band, %% of width (0 = off; key E)")
    ap.add_argument("--hsv", action="store_true", help="start in classic HSV mode (comparison)")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--save", default=None, help="write the output video here")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    seg = CloakSegmenter(a.model, a.prep, a.infer_width, a.threads)
    thr = seg.threshold
    cam = Camera(a.source, a.width, a.height)
    win = "AI Invisibility Cloak"
    display = not a.no_display

    def show(img):
        if display:
            cv2.imshow(win, img)
            cv2.waitKey(1)

    ok, first = cam.read()
    if not ok:
        raise SystemExit("no frame from source")
    H, W = first.shape[:2]
    if a.background:
        bg = cv2.resize(cv2.imread(a.background), (W, H))
    else:
        bg = capture_background(cam, a.bg_wait, a.bg_frames, show)
    # mask post-processing runs at a reduced "work" resolution (much faster morphology), alpha is upsampled
    WW = min(W, a.work_width)
    WH = int(round(H * WW / W))
    feather = max(1, int(a.feather * WW / W))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, WW // 160) | 1,) * 2)
    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(WW * a.edge_band / 100)) | 1,) * 2)
    edge_on = a.edge_band > 0
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(WW * a.grow / 100)) | 1,) * 2)
    writer = None
    if a.save:
        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    mode, use_hsv, info = 0, a.hsv, True
    prob_s, fps, n, t_start = None, 0.0, 0, time.time()
    print(__doc__.split("Keys")[1])
    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            break
        t0 = time.time()
        p = hsv_prob(cv2.resize(frame, (WW, WH))) if use_hsv else seg.prob(frame, (WW, WH))
        prob_s = p if prob_s is None or a.ema >= 1 else a.ema * p + (1 - a.ema) * prob_s
        small = cv2.resize(frame, (WW, WH), interpolation=cv2.INTER_AREA) if WW != W else frame
        alpha = refine(prob_s, thr, kernel, feather, grow, small if edge_on and not use_hsv else None, band)
        if WW != W:
            alpha = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_LINEAR)
        alpha = alpha[..., None]
        effect = (frame * (1 - alpha) + bg * alpha).astype(np.uint8)
        if mode == 0:
            out = effect
        elif mode == 1:
            out = frame.copy()
            sel = alpha[..., 0] > 0.5
            out[sel] = (out[sel] * 0.4 + np.array([255, 0, 255]) * 0.6).astype(np.uint8)
        else:
            out = np.hstack([cv2.resize(frame, (W // 2, H // 2)), cv2.resize(effect, (W // 2, H // 2))])
            out = cv2.copyMakeBorder(out, 0, H - out.shape[0], 0, W - out.shape[1], cv2.BORDER_CONSTANT)
        dt = time.time() - t0
        fps = 0.9 * fps + 0.1 / max(dt, 1e-3) if fps else 1 / max(dt, 1e-3)
        if info:
            txt = (f"{'HSV' if use_hsv else 'U-Net' + ('+edge' if edge_on else '')}  thr {thr:.2f}  {fps:4.1f} FPS  "
                   f"[{['effect', 'mask', 'side-by-side'][mode]}]  Q quit B bg M view H method +/- thr")
            cv2.putText(out, txt, (10, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, txt, (10, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if writer:
            writer.write(out)
        n += 1
        if display:
            cv2.imshow(win, out)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord("b"):
                bg = capture_background(cam, a.bg_wait, a.bg_frames, show)
                prob_s = None
            elif k == ord("m"):
                mode = (mode + 1) % 3
            elif k == ord("h"):
                use_hsv, prob_s = not use_hsv, None
            elif k in (ord("+"), ord("=")):
                thr = min(0.95, thr + 0.05)
            elif k == ord("-"):
                thr = max(0.05, thr - 0.05)
            elif k == ord("e"):
                edge_on = not edge_on
            elif k == ord("f"):
                info = not info
            elif k == ord("s"):
                fn = f"screenshot_{time.strftime('%H%M%S')}.jpg"
                cv2.imwrite(fn, out)
                print("saved", fn)
        if a.max_frames and n >= a.max_frames:
            break
    elapsed = time.time() - t_start
    print(f"{n} frames, average {n / max(elapsed, 1e-3):.1f} FPS overall (last processing {fps:.1f} FPS)")
    cam.release()
    if writer:
        writer.release()
    if display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
