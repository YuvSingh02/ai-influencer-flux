"""Read-only audit of Mira training data: V1, V2, V4 (train + val). No generation, no training, no dataset edits.

  python audit2.py fetch    # download sources into /workspace/audit2/src/<set>/  (+ source refs)
  python audit2.py score    # measurements -> scores.csv, dups.json, anchors_eye.json
  python audit2.py sheets   # numbered contact sheets (full image) + face/eye crop sheets

Measurements (per image):
  face_px, det_score      YuNet face box width (px) and detector confidence
  yaw                     |nose x - eye-midpoint x| / eye distance  (0 = frontal, ~0.5+ = near profile)
  roll                    eye-line angle in degrees
  pitch                   (nose y - eye y) / (mouth y - eye y)  (higher = looking down / high camera)
  id_mean, id_max         SFace cosine vs the 40 approved V2 photos (leave-one-out for V2 itself)
  eye_L, eye_a, eye_b     iris colour: median CIELab of the darker half of pixels in a disc around each eye landmark
  eye_dE                  colour distance (Delta E 76) from the V2 anchors' median iris colour
  sharp_face, sharp_img   variance of Laplacian (face crop resized to 256 px; whole image resized to 1024 px)
  phash, dhash            64-bit perceptual hashes; duplicate = phash Hamming <= 6, near-duplicate = <= 12 with id >= 0.80
"""
import os, sys, json, glob, csv, shutil, math
import numpy as np

A = "/workspace/audit2"; SRC = f"{A}/src"; ONNX = "/workspace/onnx/"
SETS = {"V1": ("yuvraj1205/mira-lora", "dataset/"),
        "V2": ("yuvraj1205/mira-lora", "v2/dataset_v2/"),
        "V4train": ("yuvraj1205/mira-flux-lora", "dataset/mira_v4_2026-12-13/train/"),
        "V4val": ("yuvraj1205/mira-flux-lora", "dataset/mira_v4_2026-12-13/val/")}
IMG = (".png", ".jpg", ".jpeg", ".webp")

def fetch():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(); refs = []
    for s, (repo, pre) in SETS.items():
        d = f"{SRC}/{s}"; os.makedirs(d, exist_ok=True)
        info = api.model_info(repo, files_metadata=True)
        for f in info.siblings:
            n = f.rfilename
            if not n.startswith(pre) or "/" in n[len(pre):] or "/." in n: continue
            if not n.lower().endswith(IMG + (".txt",)): continue
            dst = f"{d}/{os.path.basename(n)}"
            if not os.path.exists(dst): shutil.copy(hf_hub_download(repo, n), dst)
            if n.lower().endswith(IMG):
                refs.append(dict(set=s, file=os.path.basename(n), repo=repo, path=n, revision=info.sha,
                                 sha256=(f.lfs or {}).get("sha256") if isinstance(f.lfs, dict) else getattr(f.lfs, "sha256", None),
                                 size=f.size))
    json.dump(refs, open(f"{A}/sources.json", "w"), indent=1)
    print("fetched", len(refs), {s: sum(r["set"] == s for r in refs) for s in SETS})

def _tools():
    import cv2
    det = cv2.FaceDetectorYN.create(ONNX + "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.6)
    rec = cv2.FaceRecognizerSF.create(ONNX + "face_recognition_sface_2021dec.onnx", "")
    return cv2, det, rec

def _face(cv2, det, img):
    h, w = img.shape[:2]; s = 1.0
    if max(h, w) > 2048: s = 2048 / max(h, w); img = cv2.resize(img, (int(w * s), int(h * s)))
    det.setInputSize((img.shape[1], img.shape[0])); _, f = det.detect(img)
    if f is None or len(f) == 0: return None
    f = max(f, key=lambda r: r[2] * r[3]).copy(); f[:14] /= s
    return f

def _iris(cv2, img, f):
    """median Lab of the darker half of pixels in a disc (r = 0.16 * eye distance) around both eye landmarks"""
    re_, le = f[4:6], f[6:8]; ed = float(np.linalg.norm(le - re_)); r = max(3, int(0.16 * ed)); px = []
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    for (x, y) in (re_, le):
        x, y = int(x), int(y); y0, y1, x0, x1 = max(0, y - r), y + r, max(0, x - r), x + r
        c = lab[y0:y1, x0:x1].reshape(-1, 3).astype(float)
        if len(c) == 0: continue
        yy, xx = np.mgrid[y0:y0 + lab[y0:y1, x0:x1].shape[0], x0:x0 + lab[y0:y1, x0:x1].shape[1]]
        m = ((yy - y) ** 2 + (xx - x) ** 2 <= r * r).reshape(-1); c = c[m]
        c = c[c[:, 0] <= np.percentile(c[:, 0], 50)]; px.append(c)
    if not px: return None
    c = np.concatenate(px); L, a, b = np.median(c, 0)
    return float(L * 100 / 255), float(a - 128), float(b - 128)

def score():
    import cv2, imagehash
    from PIL import Image
    cv2_, det, rec = _tools(); refs = json.load(open(f"{A}/sources.json"))
    rows, emb = [], {}
    for r in refs:
        p = f"{SRC}/{r['set']}/{r['file']}"; img = cv2.imread(p); h, w = img.shape[:2]
        f = _face(cv2, det, img); row = dict(id=f"{r['set']}/{r['file']}", set=r["set"], file=r["file"], w=w, h=h)
        if f is not None:
            re_, le, nose, rm, lm = f[4:6], f[6:8], f[8:10], f[10:12], f[12:14]
            ed = float(np.linalg.norm(le - re_)) + 1e-6; ey = (re_[1] + le[1]) / 2; my = (rm[1] + lm[1]) / 2
            row.update(face_px=int(f[2]), det_score=round(float(f[14]), 3),
                       yaw=round(abs(nose[0] - (re_[0] + le[0]) / 2) / ed, 3),
                       roll=round(math.degrees(math.atan2(le[1] - re_[1], le[0] - re_[0])), 1),
                       pitch=round(float((nose[1] - ey) / (my - ey + 1e-6)), 3))
            emb[row["id"]] = rec.feature(rec.alignCrop(img, f))
            x, y, fw, fh = [int(v) for v in f[:4]]; crop = img[max(0, y):y + fh, max(0, x):x + fw]
            if crop.size: row["sharp_face"] = round(float(cv2.Laplacian(cv2.cvtColor(cv2.resize(crop, (256, 256)), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1)
            ir = _iris(cv2, img, f)
            if ir: row.update(eye_L=round(ir[0], 1), eye_a=round(ir[1], 1), eye_b=round(ir[2], 1))
        g = cv2.cvtColor(cv2.resize(img, (1024, int(1024 * h / w))), cv2.COLOR_BGR2GRAY)
        row["sharp_img"] = round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)
        pil = Image.open(p).convert("RGB"); row["phash"] = str(imagehash.phash(pil)); row["dhash"] = str(imagehash.dhash(pil))
        rows.append(row)
    anchors = [k for k in emb if k.startswith("V2/")]
    sim = lambda a, b: float(rec.match(emb[a], emb[b], cv2.FaceRecognizerSF_FR_COSINE))
    for row in rows:
        k = row["id"]
        if k in emb:
            s = [sim(k, a) for a in anchors if a != k]; row["id_mean"] = round(float(np.mean(s)), 3); row["id_max"] = round(max(s), 3)
    eyes = np.array([[r["eye_L"], r["eye_a"], r["eye_b"]] for r in rows if r["set"] == "V2" and "eye_L" in r and r.get("yaw", 1) < 0.35])
    med = np.median(eyes, 0); spread = np.percentile(np.linalg.norm(eyes - med, axis=1), [50, 90, 100])
    for row in rows:
        if "eye_L" in row: row["eye_dE"] = round(float(np.linalg.norm(np.array([row["eye_L"], row["eye_a"], row["eye_b"]]) - med)), 1)
    json.dump(dict(median_Lab=med.round(1).tolist(), dE_p50_p90_max=spread.round(1).tolist(), n=len(eyes)), open(f"{A}/anchors_eye.json", "w"), indent=1)
    # duplicates
    import imagehash as ih
    H = {r["id"]: ih.hex_to_hash(r["phash"]) for r in rows}; dups = []
    ids = [r["id"] for r in rows]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            d = H[ids[i]] - H[ids[j]]
            fs = sim(ids[i], ids[j]) if ids[i] in emb and ids[j] in emb else None
            if d <= 6 or (d <= 12 and fs is not None and fs >= 0.80) or (fs is not None and fs >= 0.90):
                dups.append(dict(a=ids[i], b=ids[j], phash_dist=int(d), face_cos=None if fs is None else round(fs, 3)))
    json.dump(dups, open(f"{A}/dups.json", "w"), indent=1)
    for i, row in enumerate(rows, 1): row["n"] = i
    keys = ["n", "id", "set", "file", "w", "h", "face_px", "det_score", "yaw", "roll", "pitch", "id_mean", "id_max",
            "eye_L", "eye_a", "eye_b", "eye_dE", "sharp_face", "sharp_img", "phash", "dhash"]
    with open(f"{A}/scores.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys); wr.writeheader(); [wr.writerow({k: r.get(k, "") for k in keys}) for r in rows]
    print("scored", len(rows), "faces", len(emb), "dup pairs", len(dups), "eye median", med.round(1), "spread", spread.round(1))

def sheets():
    from PIL import Image, ImageDraw, ImageFont
    import cv2
    rows = list(csv.DictReader(open(f"{A}/scores.csv"))); os.makedirs(f"{A}/sheets", exist_ok=True)
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26); small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except Exception: font = small = ImageFont.load_default()
    C, R, S = 3, 3, 512
    for si in range(0, len(rows), C * R):
        sh = Image.new("RGB", (C * S, R * (S + 40)), "black"); d = ImageDraw.Draw(sh)
        for i, r in enumerate(rows[si:si + C * R]):
            im = Image.open(f"{SRC}/{r['set']}/{r['file']}").convert("RGB"); im.thumbnail((S, S))
            x, y = (i % C) * S, (i // C) * (S + 40); sh.paste(im, (x + (S - im.width) // 2, y))
            d.text((x + 6, y + S + 6), f"#{r['n']} {r['id'][:34]}", fill="yellow", font=small)
            d.text((x + 8, y + 6), f"#{r['n']}", fill="yellow", font=font, stroke_width=3, stroke_fill="black")
            d.text((x + S - 150, y + 8), f"id {r['id_mean'] or '-'}", fill="white", font=small, stroke_width=2, stroke_fill="black")
        sh.save(f"{A}/sheets/full_{si // (C * R) + 1:02d}.jpg", quality=88)
    # face + eye crops: 6 x 5, 256 px, with yaw / eye dE
    _, det, _ = _tools(); C, R, S = 6, 5, 256; crops = []
    for r in rows:
        img = cv2.imread(f"{SRC}/{r['set']}/{r['file']}"); f = _face(cv2, det, img)
        if f is None: crops.append((r, None)); continue
        x, y, fw, fh = [int(v) for v in f[:4]]; m = int(0.25 * fw)
        c = img[max(0, y - m):y + fh + m, max(0, x - m):x + fw + m]; crops.append((r, Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))))
    for si in range(0, len(crops), C * R):
        sh = Image.new("RGB", (C * S, R * (S + 28)), "black"); d = ImageDraw.Draw(sh)
        for i, (r, c) in enumerate(crops[si:si + C * R]):
            x, y = (i % C) * S, (i // C) * (S + 28)
            if c is not None: sh.paste(c.resize((S, S)), (x, y))
            else: d.text((x + 60, y + 110), "no face", fill="red", font=font)
            d.text((x + 4, y + S + 4), f"#{r['n']} id{r['id_mean'] or '-'} yaw{r['yaw'] or '-'} dE{r['eye_dE'] or '-'}", fill="yellow", font=small)
        sh.save(f"{A}/sheets/faces_{si // (C * R) + 1:02d}.jpg", quality=90)
    print("sheets", len(glob.glob(f"{A}/sheets/*.jpg")))

if __name__ == "__main__":
    {"fetch": fetch, "score": score, "sheets": sheets}[sys.argv[1]]()
