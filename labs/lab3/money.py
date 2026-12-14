"""Зурган дээрх зоос, дэвсгэртийн нийт мөнгөн дүнг сургалтгүйгээр тооцоолох.

ЗООС
  1. Сегментаци : саарал -> Gaussian blur -> Otsu босго -> морфологи -> контур
                  -> дугуй хэлбэрийн шүүлтүүр (circularity)
  2. Таних      : зоос бүрийг templates/coins/ доторх жишиг зурагтай SIFT онцлог
                  цэгээр тааруулж (Lowe ratio test), RANSAC-аар геометр шалгана.

ДЭВСГЭРТ
  1. Байрлал    : бүх зургийн SIFT цэгийг templates/notes/ доторх жишиг бүртэй
                  тааруулж, RANSAC homography-аар дэвсгэртийн 4 буланг олно.
                  (сегментаци хэрэггүй тул дэвсгэр өнгө, эргэлт, налалт хамаагүй)
  2. Үнэ ялгах  : 500-20000-тын дэвсгэртүүд ижил хөрөгтэй тул зөвхөн SIFT-ээр
                  ялгахад найдваргүй. Олдсон хэсгийг жишигийн хэмжээнд тэгшилж
                  (warp), Lab өнгөний орон зайн тархалтын корреляцийг шалгана.
  3. Олон ширхэг: олдсон дэвсгэртийн доторх цэгүүдийг хасаад дахин хайна.

Жишиг зургийн нэр: "<үнэ>.jpg" эсвэл "<үнэ>_<тайлбар>.jpg" (ж: 100.jpg, 20000_nuur.jpg)
Үнэ 0 бол зоосны ар тал (үнэ тодорхойгүй) гэсэн үг.

Хэрэглээ:  python money.py зураг.jpg [--templates templates] [--out result.jpg]
"""
import argparse
import glob
import os

import cv2
import numpy as np

RATIO = 0.75            # Lowe ratio test

# --- зоос ---
SIZE = 256              # зоос бүрийг энэ хэмжээнд аваачиж харьцуулна
COIN_MIN_INLIERS = 10

# --- дэвсгэрт ---
NOTE_W = 600            # жишиг дэвсгэртийн өргөн
SCENE_MAX = 1600        # оролтын зургийн урт талын дээд хэмжээ
NOTE_MIN_INLIERS = 12
NOTE_MIN_COLOR = 0.55   # өнгөний корреляцийн доод босго
GRID = (24, 12)         # өнгөний тархалтыг харьцуулах тор


def load_templates(folder):
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        img = cv2.imread(path)
        if img is None:
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        out.append((int(name.split("_")[0]), name, img))
    return out


# ============================== ЗООС ==============================

def segment_coins(img):
    """Цайвар дэвсгэр дээрх зооснуудыг олж (x, y, r) жагсаалт буцаана."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=2)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.002 * img.shape[0] * img.shape[1]
    coins = []
    for c in contours:
        c = cv2.convexHull(c)           # гялбаанаас үүссэн хонхорыг дүүргэнэ
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        perim = cv2.arcLength(c, True)
        if 4 * np.pi * area / (perim * perim) < 0.8:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        coins.append((int(x), int(y), int(r)))
    return coins


def normalize_coin(img, circle=None):
    """Зоосыг тайрч, SIZE x SIZE болгож, дугуй маск + CLAHE хийнэ."""
    if circle is not None:
        x, y, r = circle
        pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        img = pad[y:y + 2 * r, x:x + 2 * r]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(mask, (SIZE // 2, SIZE // 2), SIZE // 2 - 2, 255, -1)
    return gray, mask


class CoinMatcher:
    def __init__(self, folder):
        self.sift = cv2.SIFT_create()
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.templates = []
        for value, name, img in load_templates(folder):
            kp, des = self.sift.detectAndCompute(*normalize_coin(img))
            self.templates.append((value, name, kp, des))

    def classify(self, img, circle):
        """(үнэ, нэр, inlier тоо) буцаана. Танигдаагүй бол үнэ None."""
        kp, des = self.sift.detectAndCompute(*normalize_coin(img, circle))
        best = (None, "?", 0)
        if des is None or len(kp) < 4:
            return best
        for value, name, tkp, tdes in self.templates:
            pairs = self.bf.knnMatch(des, tdes, k=2)
            good = [m for m, n in pairs if m.distance < RATIO * n.distance]
            if len(good) < 4:
                continue
            src = np.float32([kp[m.queryIdx].pt for m in good])
            dst = np.float32([tkp[m.trainIdx].pt for m in good])
            # зоос зөвхөн эргэнэ/томорно -> similarity хувиргалт хангалттай
            _, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                 ransacReprojThreshold=5.0)
            n_inl = int(inl.sum()) if inl is not None else 0
            if n_inl > best[2]:
                best = (value, name, n_inl)
        if best[2] < COIN_MIN_INLIERS:
            return (None, "?", best[2])
        return best


# ============================ ДЭВСГЭРТ ============================

def color_layout(img):
    """Өнгөний (Lab a,b) орон зайн тархалт: жижиг тор дээрх дундаж."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    small = cv2.resize(lab, GRID, interpolation=cv2.INTER_AREA).astype(np.float32)
    return small[:, :, 1:].reshape(-1)          # гэрэлтүүлэг (L)-ийг хаяна


def color_similarity(a, b):
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 1e-6 else 0.0


def valid_quad(quad, tw, th, img_area):
    """Homography-аар гарсан дөрвөн өнцөгт дэвсгэрттэй төстэй эсэх."""
    q = quad.reshape(4, 2).astype(np.float32)
    if not cv2.isContourConvex(q):
        return False
    area = cv2.contourArea(q)
    if area < 0.004 * img_area or area > 1.2 * img_area:
        return False
    side = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
    if min(side) < 15:
        return False
    if not (0.5 < side[0] / side[2] < 2.0 and 0.5 < side[1] / side[3] < 2.0):
        return False
    aspect = (side[0] + side[2]) / (side[1] + side[3])
    return 0.5 < aspect / (tw / th) < 2.0


class NoteMatcher:
    def __init__(self, folder):
        self.sift = cv2.SIFT_create()
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.templates = []
        for value, name, img in load_templates(folder):
            h = round(img.shape[0] * NOTE_W / img.shape[1])
            img = cv2.resize(img, (NOTE_W, h), interpolation=cv2.INTER_AREA)
            kp, des = self.sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
            pts = np.float32([k.pt for k in kp])
            self.templates.append(dict(value=value, name=name, pts=pts, des=des,
                                       size=(NOTE_W, h), color=color_layout(img)))

    def detect(self, img):
        """[(quad 4x2, үнэ, нэр, inliers, өнгөний оноо)] буцаана."""
        if not self.templates:
            return []
        scale = min(1.0, SCENE_MAX / max(img.shape[:2]))
        scene = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
        kp, des = self.sift.detectAndCompute(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), None)
        if des is None:
            return []
        spts = np.float32([k.pt for k in kp])
        img_area = scene.shape[0] * scene.shape[1]

        # зургийн цэг -> жишигийн цэг (нэг төрлийн олон дэвсгэрт байсан ч ratio test ажиллана)
        matches = []
        for t in self.templates:
            pairs = self.bf.knnMatch(des, t["des"], k=2)
            good = [(m.queryIdx, m.trainIdx) for m, n in pairs if m.distance < RATIO * n.distance]
            matches.append(np.array(good, dtype=int).reshape(-1, 2))

        alive = np.ones(len(kp), bool)
        found = []
        while True:
            best = None
            for t, mt in zip(self.templates, matches):
                mt = mt[alive[mt[:, 0]]]
                if len(mt) < NOTE_MIN_INLIERS:
                    continue
                H, inl = cv2.findHomography(t["pts"][mt[:, 1]], spts[mt[:, 0]], cv2.RANSAC, 4.0)
                if H is None or int(inl.sum()) < NOTE_MIN_INLIERS:
                    continue
                tw, th = t["size"]
                corners = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
                quad = cv2.perspectiveTransform(corners, H).reshape(4, 2)
                if not valid_quad(quad, tw, th, img_area):
                    continue
                # олдсон хэсгийг жишигийн хэмжээнд тэгшилж өнгийг харьцуулна
                warped = cv2.warpPerspective(scene, np.linalg.inv(H), (tw, th))
                col = color_similarity(color_layout(warped), t["color"])
                if col < NOTE_MIN_COLOR:
                    continue
                score = int(inl.sum()) * col
                if best is None or score > best[0]:
                    best = (score, quad, t, int(inl.sum()), col)
            if best is None:
                break
            _, quad, t, n_inl, col = best
            found.append((quad / scale, t["value"], t["name"], n_inl, col))
            # энэ дэвсгэртийн доторх цэгүүдийг хасаж, дараагийнхыг хайна
            inside = np.array([cv2.pointPolygonTest(quad, (float(x), float(y)), False) >= 0
                               for x, y in spts])
            alive &= ~inside
        return found


# ============================== НИЙТ ==============================

def count_money(img, template_dir):
    notes = NoteMatcher(os.path.join(template_dir, "notes")).detect(img)
    coin_matcher = CoinMatcher(os.path.join(template_dir, "coins"))
    coins = []
    if coin_matcher.templates:
        for circle in segment_coins(img):
            x, y, r = circle
            if any(cv2.pointPolygonTest(q.astype(np.float32), (float(x), float(y)), False) >= 0
                   for q, *_ in notes):
                continue                    # дэвсгэрт дээрх дугуй хээ
            value, name, score = coin_matcher.classify(img, circle)
            if value is None and notes:
                continue                    # дэвсгэртийн зурган дээрх танигдаагүй толбо
            coins.append((circle, value, name, score))
    total = sum(v for _, v, *_ in notes) + sum(v for _, v, _, _ in coins if v)
    return total, coins, notes


def draw(img, total, coins, notes):
    out = img.copy()
    th = max(2, round(max(img.shape[:2]) / 400))
    fs = max(0.6, max(img.shape[:2]) / 1200)
    for quad, value, name, n_inl, col in notes:
        q = quad.astype(np.int32)
        cv2.polylines(out, [q], True, (0, 160, 0), th)
        cx, cy = q.mean(axis=0).astype(int)
        cv2.putText(out, str(value), (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 3)
        cv2.putText(out, str(value), (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), th)
    for (x, y, r), value, name, score in coins:
        color = (0, 160, 0) if value else (0, 0, 255) if value is None else (160, 160, 160)
        label = "?" if value is None else ("ar tal" if value == 0 else str(value))
        cv2.circle(out, (x, y), r, color, th)
        cv2.putText(out, label, (x - r, y - r - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, color, th)
    text = f"Niit: {total} MNT"
    cv2.putText(out, text, (10, int(35 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 3)
    cv2.putText(out, text, (10, int(35 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 0, 0), th)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--templates", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates"))
    ap.add_argument("--out", default="result.jpg")
    args = ap.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Зураг уншиж чадсангүй: {args.image}")
    total, coins, notes = count_money(image, args.templates)
    for quad, value, name, n_inl, col in notes:
        cx, cy = quad.mean(axis=0)
        print(f"  дэвсгэрт ({cx:5.0f},{cy:5.0f})  ->  {name:14s} inliers={n_inl} өнгө={col:.2f}")
    for (x, y, r), value, name, score in coins:
        print(f"  зоос     ({x:5d},{y:5d}) r={r:3d}  ->  {name:10s} inliers={score}")
    print(f"Дэвсгэрт: {len(notes)},  Зоос: {len(coins)},  Нийт дүн: {total} төгрөг")
    cv2.imwrite(args.out, draw(image, total, coins, notes))
