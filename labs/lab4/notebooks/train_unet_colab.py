# %% [markdown]
# # Invisibility Cloak — U-Net training (Google Colab)
#
# **Before you start:**
# 1. Upload `cloak_dataset_720.zip` to the `MyDrive/cloak/` folder in Google Drive.
# 2. Choose **Runtime → Change runtime type → T4 GPU**.
# 3. **Runtime → Run all**. It takes ~20–30 minutes on a T4.
#
# Results are saved to `MyDrive/cloak/outputs/`:
# - `best_model.pt`: the best weights by val IoU.
# - `cloak_unet.onnx`: for real-time inference on the laptop CPU.
# - `metrics.json`, charts, and prediction images.
#
# Principles:
# - Augmentation is applied **only to train**.
# - The model is selected on **val**.
# - **Test** is evaluated only once, at the very end.
# - The split is fixed by background (test = bg01, bg06, which are never seen in training).

# %%
# ---------------------------------------------------------------- parameters (change only these)
DRIVE_ZIP = "/content/drive/MyDrive/cloak/cloak_dataset_720.zip"
OUT_DIR = "/content/drive/MyDrive/cloak/outputs"
ENCODER = "mobilenet_v2"        # light enough for CPU real-time; heavier option: "resnet34"
ENCODER_WEIGHTS = "imagenet"    # None = train from scratch (worse with only ~750 images)
TRAIN_CROP = 384                # random square crop (orientation-agnostic: webcam is landscape)
EVAL_WIDTH = 352                # val/test: resize to this width keeping aspect, pad to /32
EPOCHS = 40
BATCH = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42
VERIFIED_ONLY = True            # train/eval only on human-verified masks (all 1060 are)
SMOKE = False                   # True = tiny quick run (code check only)

# %%
import os, sys, json, time, random, zipfile, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "onnx",
                    "onnxruntime"], check=True)
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_ROOT = "/content/data"
else:  # local smoke test
    DRIVE_ZIP = os.environ.get("CLOAK_ZIP", DRIVE_ZIP)
    OUT_DIR = os.environ.get("CLOAK_OUT", "outputs_local")
    DATA_ROOT = os.environ.get("CLOAK_DATA", "data_local")
    SMOKE = os.environ.get("CLOAK_SMOKE", "1") == "1"
os.makedirs(OUT_DIR, exist_ok=True)

import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from torchvision import tv_tensors
import matplotlib
matplotlib.use("Agg") if not IN_COLAB else None
import matplotlib.pyplot as plt

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
if IN_COLAB and DEVICE != "cuda":
    print("WARNING: no GPU — Runtime → Change runtime type → T4 GPU")

# %%
# ---------------------------------------------------------------- data
if not os.path.exists(os.path.join(DATA_ROOT, "cloak_dataset_720", "manifest.csv")):
    os.makedirs(DATA_ROOT, exist_ok=True)
    with zipfile.ZipFile(DRIVE_ZIP) as z:
        z.extractall(DATA_ROOT)
ROOT = os.path.join(DATA_ROOT, "cloak_dataset_720")
man = pd.read_csv(os.path.join(ROOT, "manifest.csv"))
if VERIFIED_ONLY:
    man = man[man.annotation_status.isin(["human_approved", "corrected"])]
print(man.groupby("split").agg(n=("image_id", "size"), backgrounds=("background_id", lambda s: sorted(set(s)))))
# leakage guard: a background must live in exactly one split
assert man.groupby("background_id").split.nunique().max() == 1, "background leakage across splits!"

def load_pair(r):
    im = cv2.cvtColor(cv2.imread(os.path.join(ROOT, r.image_path)), cv2.COLOR_BGR2RGB)
    m = (cv2.imread(os.path.join(ROOT, r.mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)  # 255 -> 1
    assert im.shape[:2] == m.shape
    return im, m

splits = {s: man[man.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
if SMOKE:
    splits = {s: d.groupby("background_id").head(3).reset_index(drop=True) for s, d in splits.items()}
cache = {s: [load_pair(r) for r in d.itertuples()] for s, d in splits.items()}  # ~1.5 GB RAM
print({s: len(v) for s, v in cache.items()})

train_tf = v2.Compose([
    v2.RandomResizedCrop((TRAIN_CROP, TRAIN_CROP), scale=(0.2, 1.0), ratio=(0.5, 2.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.RandomApply([v2.RandomRotation(15)], p=0.3),
    # colour: brightness/contrast/saturation vary a lot between rooms; hue only slightly (cloak stays green)
    v2.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.3, hue=0.02),
    v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
])
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

class TrainSet(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        im, m = self.items[i]
        img = tv_tensors.Image(torch.from_numpy(im).permute(2, 0, 1))
        msk = tv_tensors.Mask(torch.from_numpy(m)[None])
        img, msk = train_tf(img, msk)                    # mask uses nearest interpolation automatically
        x = (img.float() / 255 - MEAN) / STD
        return x, msk.float()

def prep_eval(im):
    """keep aspect: width -> EVAL_WIDTH, pad bottom/right to a multiple of 32"""
    h, w = im.shape[:2]
    nh = int(round(h * EVAL_WIDTH / w))
    r = cv2.resize(im, (EVAL_WIDTH, nh), interpolation=cv2.INTER_AREA)
    ph, pw = (-nh) % 32, (-EVAL_WIDTH) % 32
    r = cv2.copyMakeBorder(r, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    x = (torch.from_numpy(r).permute(2, 0, 1).float() / 255 - MEAN) / STD
    return x[None], (nh, EVAL_WIDTH)

train_dl = DataLoader(TrainSet(cache["train"]), batch_size=min(BATCH, len(cache["train"])), shuffle=True,
                      num_workers=2 if IN_COLAB else 0, drop_last=True, pin_memory=DEVICE == "cuda",
                      generator=torch.Generator().manual_seed(SEED))

# preview of augmented training samples
xb, mb = next(iter(train_dl))
fig, ax = plt.subplots(2, 6, figsize=(14, 5))
for k in range(6):
    img = (xb[k] * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
    ax[0, k].imshow(img); ax[1, k].imshow(mb[k, 0], cmap="gray"); ax[0, k].axis("off"); ax[1, k].axis("off")
plt.suptitle("Augmented training samples (top) and masks (bottom)"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "aug_preview.png"), dpi=90); plt.show()

# %%
# ---------------------------------------------------------------- model, loss, optimiser
model = smp.Unet(encoder_name=ENCODER, encoder_weights=None if SMOKE else ENCODER_WEIGHTS, in_channels=3,
                 classes=1).to(DEVICE)
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()

bce = nn.BCEWithLogitsLoss()
loss_fn = lambda lg, t: bce(lg, t) + dice_loss(lg, t)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
epochs = 2 if SMOKE else EPOCHS
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * len(train_dl), pct_start=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")

@torch.no_grad()
def predict_prob(im):
    model.eval()
    x, (h, w) = prep_eval(im)
    with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        lg = model(x.to(DEVICE))
    return torch.sigmoid(lg.float())[0, 0, :h, :w].cpu().numpy()

@torch.no_grad()
def evaluate(items, thr=0.5, keep_probs=False):
    """IoU/Dice over positives (micro, at eval resolution), per-image IoU, and false-positive area on negatives"""
    I = U = P = G = 0; per, fp_neg, probs = [], [], []
    for im, m in items:
        pr = predict_prob(im)
        gt = cv2.resize(m, (pr.shape[1], pr.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        pb = pr >= thr
        if keep_probs: probs.append((pr, gt))
        if gt.sum() == 0:
            fp_neg.append(pb.mean()); continue
        i, u = (pb & gt).sum(), (pb | gt).sum()
        I += i; U += u; P += pb.sum(); G += gt.sum(); per.append(i / u)
    return {"iou": I / max(U, 1), "dice": 2 * I / max(P + G, 1), "mean_img_iou": float(np.mean(per)) if per else 0,
            "neg_fp_area": float(np.mean(fp_neg)) if fp_neg else None, "n": len(items)}, probs

# %%
# ---------------------------------------------------------------- training (best model chosen on VAL)
hist, best, t0 = [], -1, time.time()
for ep in range(1, epochs + 1):
    model.train(); tl = 0
    for x, y in train_dl:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tl += loss.item() * len(x)
    vm, _ = evaluate(cache["val"])
    hist.append({"epoch": ep, "train_loss": tl / (len(train_dl) * train_dl.batch_size), **{f"val_{k}": v for k, v in vm.items() if k != "n"}})
    if vm["iou"] > best:
        best = vm["iou"]; torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_model.pt"))
    print(f"ep {ep:02d}  loss {hist[-1]['train_loss']:.4f}  val IoU {vm['iou']:.4f}  Dice {vm['dice']:.4f}  "
          f"neg FP {vm['neg_fp_area']}  {'*best*' if vm['iou'] == best else ''}  ({time.time() - t0:.0f}s)")
pd.DataFrame(hist).to_csv(os.path.join(OUT_DIR, "history.csv"), index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
h = pd.DataFrame(hist)
ax[0].plot(h.epoch, h.train_loss, color="#257de0", lw=2); ax[0].set_title("train loss (BCE + Dice)"); ax[0].set_xlabel("epoch")
ax[1].plot(h.epoch, h.val_iou, color="#257de0", lw=2); ax[1].set_title("val IoU"); ax[1].set_xlabel("epoch")
for a in ax: a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=110); plt.show()

# %%
# ---------------------------------------------------------------- threshold chosen on VAL, then TEST once
model.load_state_dict(torch.load(os.path.join(OUT_DIR, "best_model.pt"), map_location=DEVICE))
_, vprobs = evaluate(cache["val"], keep_probs=True)
cands = np.arange(0.3, 0.71, 0.05)
def iou_at(t):
    I = sum(((p >= t) & g).sum() for p, g in vprobs if g.any()); U = sum(((p >= t) | g).sum() for p, g in vprobs if g.any())
    return I / max(U, 1)
THR = round(float(cands[int(np.argmax([iou_at(t) for t in cands]))]), 2)
val_m, _ = evaluate(cache["val"], THR)
test_m, tprobs = evaluate(cache["test"], THR, keep_probs=True)   # the ONLY time test is used
per_bg = {}
for (r, (pr, gt)) in zip(splits["test"].itertuples(), tprobs):
    if gt.any():
        d = per_bg.setdefault(r.background_id, [0, 0]); pb = pr >= THR
        d[0] += (pb & gt).sum(); d[1] += (pb | gt).sum()
per_bg = {k: round(i / u, 4) for k, (i, u) in per_bg.items()}
metrics = {"threshold_from_val": THR, "val": val_m, "test": test_m, "test_iou_per_background": per_bg,
           "best_val_iou_during_training": best, "config": {k: globals()[k] for k in (
               "ENCODER", "ENCODER_WEIGHTS", "TRAIN_CROP", "EVAL_WIDTH", "EPOCHS", "BATCH", "LR", "SEED", "SMOKE")}}
json.dump(metrics, open(os.path.join(OUT_DIR, "metrics.json"), "w"), indent=1, default=float)
print(json.dumps(metrics, indent=1, default=float))

# %%
# ---------------------------------------------------------------- qualitative results on TEST
idx = np.linspace(0, len(cache["test"]) - 1, 6).astype(int)
fig, ax = plt.subplots(3, 6, figsize=(15, 9))
for c, k in enumerate(idx):
    im, m = cache["test"][k]; pr = predict_prob(im) >= THR
    small = cv2.resize(im, (pr.shape[1], pr.shape[0]))
    ov = small.copy(); ov[pr] = (ov[pr] * 0.4 + np.array([255, 0, 255]) * 0.6).astype(np.uint8)
    ax[0, c].imshow(small); ax[1, c].imshow(cv2.resize(m, (pr.shape[1], pr.shape[0]), interpolation=cv2.INTER_NEAREST), cmap="gray")
    ax[2, c].imshow(ov); ax[0, c].set_title(splits["test"].image_id[k][-17:], fontsize=8)
    for rr in range(3): ax[rr, c].axis("off")
ax[0, 0].set_ylabel("image"); ax[1, 0].set_ylabel("ground truth"); ax[2, 0].set_ylabel("prediction")
plt.suptitle(f"TEST (unseen backgrounds) — IoU {test_m['iou']:.3f}"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "test_predictions.png"), dpi=90); plt.show()

# %%
# ---------------------------------------------------------------- export for the real-time demo (CPU)
model = model.float().cpu().eval()
dummy = torch.randn(1, 3, 640, 352)
onnx_path = os.path.join(OUT_DIR, "cloak_unet.onnx")
kw = dict(input_names=["image"], output_names=["logits"], opset_version=17,
          dynamic_axes={"image": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}})
try:
    torch.onnx.export(model, dummy, onnx_path, dynamo=False, **kw)
except TypeError:  # older torch without the `dynamo` argument
    torch.onnx.export(model, dummy, onnx_path, **kw)
import onnxruntime as ort
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
for shape in [(1, 3, 640, 352), (1, 3, 352, 640), (1, 3, 288, 512)]:   # portrait, landscape webcam, smaller
    x = np.random.randn(*shape).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    out = sess.run(None, {"image": x})[0]
    t = time.time()
    for _ in range(10): sess.run(None, {"image": x})
    print(f"ONNX {shape}: max|diff| vs torch {np.abs(out - ref).max():.2e}, CPU {(time.time() - t) / 10 * 1000:.0f} ms/frame (CPU of this runtime; the demo laptop differs)")
json.dump({"mean": MEAN.flatten().tolist(), "std": STD.flatten().tolist(), "threshold": THR, "input": "RGB, 0-1, normalised, H and W multiple of 32"},
          open(os.path.join(OUT_DIR, "preprocessing.json"), "w"), indent=1)
print("saved to", OUT_DIR, os.listdir(OUT_DIR))
