"""Per-image face crop + full preview with scores and bin/reason, for the 30 shortlisted images (read-only).
  python previews.py   -> /workspace/scan/review/{faces,full}/S<n>.jpg, sheets, review.zip
"""
import csv, json, os, zipfile, glob, shutil
import cv2
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); O = "/workspace/scan"; R = f"{O}/review"
S = json.load(open(f"{HERE}/shortlist.json")); rows = {r["n"]: r for r in csv.DictReader(open(f"{O}/scores.csv"))}
loc = {r["path"]: r["local"] for r in json.load(open(f"{O}/sources.json"))}
F = lambda s, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), s)
det = cv2.FaceDetectorYN.create("/workspace/onnx/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.6)
shutil.rmtree(R, ignore_errors=True); os.makedirs(f"{R}/faces"); os.makedirs(f"{R}/full")
COL = {"TRAINING_CANDIDATE": (60, 200, 90), "GUIDE": (240, 190, 40), "EXCLUDED": (220, 70, 70)}

def caption(im, it, r, h=150):
    W = im.width; c = Image.new("RGB", (W, im.height + h), "black"); c.paste(im, (0, 0)); d = ImageDraw.Draw(c); y = im.height + 4
    d.text((6, y), f"S{it['n']:04d}  {it['bin']}", fill=COL[it["bin"]], font=F(20, True))
    d.text((6, y + 26), f"SFace mean5 {r['sf_mean5'] or '-'} | C14 {r['sf_C14'] or '-'} | C24 {r['sf_C24'] or '-'} | eye L {r['eye_L'] or '-'} | yaw {r['yaw'] or '-'}", fill="white", font=F(13))
    d.text((6, y + 46), it["category"][:90], fill="white", font=F(13))
    txt = it["bin_reason"]; lines = [txt[i:i + 95] for i in range(0, min(len(txt), 285), 95)]
    for k, l in enumerate(lines): d.text((6, y + 68 + 18 * k), l, fill=COL[it["bin"]], font=F(13))
    return c

for it in S["items"]:
    r = rows[str(it["n"])]; p = loc[r["path"]]; img = cv2.imread(p); H, W = img.shape[:2]
    full = Image.open(p).convert("RGB"); full.thumbnail((600, 900)); caption(full, it, r).save(f"{R}/full/S{it['n']:04d}.jpg", quality=88)
    det.setInputSize((W, H)); _, fs = det.detect(img)
    if fs is None: face = Image.new("RGB", (512, 512), (30, 30, 30)); ImageDraw.Draw(face).text((150, 240), "no face (back view)", fill="white", font=F(22))
    else:
        q = max(fs, key=lambda z: z[2] * z[3]); x, y, w, h = [int(v) for v in q[:4]]; m = int(0.45 * max(w, h))
        face = Image.fromarray(cv2.cvtColor(img[max(0, y - m):y + h + m, max(0, x - m):x + w + m], cv2.COLOR_BGR2RGB)).resize((512, 512), Image.LANCZOS)
    caption(face, it, r).save(f"{R}/faces/S{it['n']:04d}.jpg", quality=90)

def grid(files, out, title, cols=5):
    ims = [Image.open(f) for f in files]; w = max(i.width for i in ims); h = max(i.height for i in ims); rr = (len(ims) + cols - 1) // cols
    sh = Image.new("RGB", (cols * w, rr * h + 50), "black"); ImageDraw.Draw(sh).text((10, 12), title, fill="white", font=F(26, True))
    for k, i in enumerate(ims): sh.paste(i, ((k % cols) * w, 50 + (k // cols) * h))
    sh.save(out, quality=85)
order = {"TRAINING_CANDIDATE": 0, "GUIDE": 1, "EXCLUDED": 2}; its = sorted(S["items"], key=lambda i: (order[i["bin"]], i["n"]))
for b in order:
    fs_ = [f"{R}/faces/S{i['n']:04d}.jpg" for i in its if i["bin"] == b]
    if fs_: grid(fs_, f"{R}/faces_{b.lower()}.jpg", f"Face crops - {b} (scores + reasons under each)")
for s in glob.glob(f"{O}/shortlist_sheet_*.jpg"): shutil.copy(s, R)
z = zipfile.ZipFile(f"/workspace/review.zip", "w")
for f in glob.glob(f"{R}/**/*.jpg", recursive=True): z.write(f, os.path.relpath(f, R))
z.close(); print("review files", len(glob.glob(f"{R}/**/*.jpg", recursive=True)), os.path.getsize("/workspace/review.zip"))
