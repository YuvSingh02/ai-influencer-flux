"""Read-only scan of ALL previously generated Mira images for full-body / angle / pose / emotion candidates.
No generation, no training, no new models (YuNet + SFace gate only). Existing datasets are only read.
  python scan.py fetch    -> /workspace/scan/src/<group>/...  + sources.json
  python scan.py score    -> scores.csv (SFace vs the 5 approved primaries, eye colour, yaw/pitch, shot size, pHash, dups)
  python scan.py sheets   -> sheets/faces_*.jpg (face crops) + sheets/full_*.jpg (whole images), numbered
  python scan.py publish  -> HF identity/scan_shortlist_2026-12-14/ (shortlist from shortlist.json in this folder)
"""
import os, sys, json, glob, csv, shutil, hashlib, math
import numpy as np

O = "/workspace/scan"; SRC = f"{O}/src"; ONNX = "/workspace/onnx/"; HERE = os.path.dirname(os.path.abspath(__file__))
L, F = "yuvraj1205/mira-lora", "yuvraj1205/mira-flux-lora"
GROUPS = {   # group: (repo, folder prefix, note)
    "v1_raw": (L, "raw/", "v1 raw generations"), "v1_samples": (L, "samples/", "v1 samples"), "design": (L, "design/", "design concepts"),
    "week1": (L, "week1/", "week1 content posts"), "v2_samples": (L, "v2/samples/photos/", "v2 samples"),
    "v3": (L, "v3/dataset_v3/", "V3 dataset"), "v31": (L, "v3/dataset_v3b/", "V3.1 dataset"), "v3_samples": (L, "v3/samples/", "v3 samples"),
    "bank12": (F, "bank/mira/validation/", "Bank12 validation"), "bench_v2_raw": (F, "bench/v4/v2/raw/", "V2 LoRA benchmark raw"),
    "bench_v2_fixed": (F, "bench/v4/v2/fixed/", "V2 LoRA benchmark + face pass"),
    **{f"bench_{s}_{k}": (F, f"bench/v4/v4_{s}/{k}/", f"V4 {s} benchmark {k}") for s in ["s1500", "s2500", "s3000", "s3500"] for k in ["raw", "fixed"]},
    "depth": (F, "bench/depth_2026-12-13/", "depth/mannequin tests"), "hybrid": (F, "hybrid/mira_v2v4_2026-12-13/", "V2/V4 hybrid"),
    "gap_pilot": (F, "dataset/gap_pilot_2026-12-13/", "gap pilot (v2)"), "gap21": (F, "dataset/gap21_2026-12-13/", "gap21 (V4 build)"),
    "gap3": (F, "dataset/gap3_2026-12-13/", "gap3 (V4 build)"), "gap4": (F, "dataset/gap4_2026-12-13/", "gap4 (V4 build)"),
    "v4_hair": (F, "dataset/mira_v4_2026-12-13/hair/", "V4 hair tests"), "v4_trainsamples": (F, "train/v4/samples/", "V4 training samples"),
}
SKIP = ("sheet", "checkpoint", "maps/", "/.thumbs", "depth_", "grid", "contact")
PRIMARY = {"C24": "121", "C02": "007", "C14": "073", "C01": "001", "C03": "011"}

def fetch():
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi(); refs = []; files = {L: api.list_repo_files(L), F: api.list_repo_files(F)}
    pats = {L: [], F: []}
    for g, (repo, pre, note) in GROUPS.items():
        for f in files[repo]:
            if f.startswith(pre) and f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and not any(s in f.lower() for s in SKIP):
                if g == "depth" and "/maps/" in f: continue
                pats[repo].append(f); refs.append(dict(group=g, repo=repo, path=f, note=note))
    for repo in (L, F):
        d = snapshot_download(repo, allow_patterns=pats[repo], max_workers=16)
        for r in refs:
            if r["repo"] == repo:
                dst = f"{SRC}/{r['group']}/{r['path'].replace('/', '__')}"; os.makedirs(os.path.dirname(dst), exist_ok=True)
                if not os.path.exists(dst): shutil.copy(f"{d}/{r['path']}", dst)
                r["local"] = dst; r["sha256"] = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    # approved V2 photos (already local from the audit) for duplicate detection
    json.dump(refs, open(f"{O}/sources.json", "w"), indent=1); print("fetched", len(refs))

def score():
    import cv2, imagehash
    from PIL import Image
    det = cv2.FaceDetectorYN.create(ONNX + "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.6)
    rec = cv2.FaceRecognizerSF.create(ONNX + "face_recognition_sface_2021dec.onnx", "")
    refs = json.load(open(f"{O}/sources.json"))
    P = {}
    for cid, n in PRIMARY.items():
        img = cv2.imread(f"/workspace/audit2/src/V2/{n}.png"); det.setInputSize((img.shape[1], img.shape[0])); _, f = det.detect(img)
        f = max(f, key=lambda r: r[2] * r[3]); P[cid] = rec.feature(rec.alignCrop(img, f))
    eye_ref = np.array([9.8, 5.0, 5.0])
    appr = {str(imagehash.phash(Image.open(p).convert("RGB"))): os.path.basename(p) for p in glob.glob("/workspace/audit2/src/V2/*.png")}
    rows = []
    for i, r in enumerate(refs, 1):
        img = cv2.imread(r["local"])
        if img is None: continue
        H, W = img.shape[:2]; row = dict(n=i, group=r["group"], path=r["path"], w=W, h=H)
        det.setInputSize((W, H)); _, fs = det.detect(img)
        fs = [] if fs is None else sorted(fs, key=lambda q: -q[2] * q[3]); row["n_faces"] = len(fs)
        if fs:
            f = fs[0]; re_, le, nose = f[4:6], f[6:8], f[8:10]; ed = float(np.linalg.norm(le - re_)) + 1e-6
            row.update(face_px=int(f[2]), face_h_frac=round(float(f[3] / H), 3), det=round(float(f[14]), 2),
                       yaw=round(abs(nose[0] - (re_[0] + le[0]) / 2) / ed, 3),
                       pitch=round(float((nose[1] - (re_[1] + le[1]) / 2) / ((f[11] + f[13]) / 2 - (re_[1] + le[1]) / 2 + 1e-6)), 3))
            e = rec.feature(rec.alignCrop(img, f)); s = {c: float(rec.match(e, P[c], cv2.FaceRecognizerSF_FR_COSINE)) for c in P}
            row.update(sf_mean5=round(float(np.mean(list(s.values()))), 3), sf_min5=round(min(s.values()), 3), sf_C14=round(s["C14"], 3), sf_C24=round(s["C24"], 3))
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float); rr = max(2, int(0.16 * ed)); px = []
            for (x, y) in (re_, le):
                x, y = int(x), int(y); c = lab[max(0, y - rr):y + rr + 1, max(0, x - rr):x + rr + 1].reshape(-1, 3)
                if len(c): px.append(c[c[:, 0] <= np.percentile(c[:, 0], 50)])
            if px:
                Lm, a, b = np.median(np.concatenate(px), 0); v = np.array([Lm * 100 / 255, a - 128, b - 128])
                row.update(eye_L=round(v[0], 1), eye_dE=round(float(np.linalg.norm(v - eye_ref)), 1))
        fh = row.get("face_h_frac", 0)
        row["shot"] = "no face" if not fs else ("full" if fh < 0.075 else "three-quarter length" if fh < 0.13 else "medium" if fh < 0.22 else "close-up")
        y = row.get("yaw")
        row["angle"] = "back/no face" if not fs else ("front" if y < 0.15 else "slight turn" if y < 0.35 else "three-quarter/profile")
        ph = imagehash.phash(Image.open(r["local"]).convert("RGB")); row["phash"] = str(ph)
        row["dup_of_approved"] = next((v for k, v in appr.items() if (imagehash.hex_to_hash(k) - ph) <= 6), "")
        rows.append(row)
        if i % 100 == 0: print(i, flush=True)
    keys = ["n", "group", "path", "w", "h", "n_faces", "face_px", "face_h_frac", "det", "yaw", "pitch", "shot", "angle", "sf_mean5", "sf_min5",
            "sf_C14", "sf_C24", "eye_L", "eye_dE", "phash", "dup_of_approved"]
    with open(f"{O}/scores.csv", "w", newline="") as fh_:
        w = csv.DictWriter(fh_, keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("scored", len(rows))

def sheets():
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    FT = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)
    rows = list(csv.DictReader(open(f"{O}/scores.csv"))); os.makedirs(f"{O}/sheets", exist_ok=True)
    loc = {r["path"]: r["local"] for r in json.load(open(f"{O}/sources.json"))}
    f = lambda x: float(x) if x not in ("", None) else None
    # 1) face sheet: every image with a face >= 40 px, sorted by group then SFace (best first)
    fr = [r for r in rows if f(r["face_px"]) and f(r["face_px"]) >= 40 and not r["dup_of_approved"]]
    fr.sort(key=lambda r: (r["group"], -(f(r["sf_mean5"]) or 0)))
    det = cv2.FaceDetectorYN.create(ONNX + "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.6)
    C, R, S = 8, 5, 200
    for si in range(0, len(fr), C * R):
        sh = Image.new("RGB", (C * S, R * (S + 40)), "black"); d = ImageDraw.Draw(sh)
        for i, r in enumerate(fr[si:si + C * R]):
            img = cv2.imread(loc[r["path"]]); det.setInputSize((img.shape[1], img.shape[0])); _, fs = det.detect(img)
            x, y = (i % C) * S, (i // C) * (S + 40)
            if fs is not None:
                q = max(fs, key=lambda z: z[2] * z[3]); a, b, w, h = [int(v) for v in q[:4]]; m = int(0.3 * w)
                c = img[max(0, b - m):b + h + m, max(0, a - m):a + w + m]
                sh.paste(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)).resize((S, S)), (x, y))
            d.text((x + 3, y + 3), r["n"], fill="yellow", font=FT(20, True), stroke_width=2, stroke_fill="black")
            d.text((x + 3, y + S + 2), f"{r['group'][:14]} {r['sf_mean5']}", fill="yellow", font=FT(13))
            d.text((x + 3, y + S + 20), f"L{r['eye_L']} {r['shot'][:5]} {r['angle'][:5]}", fill="yellow", font=FT(13))
        sh.save(f"{O}/sheets/faces_{si // (C * R) + 1:02d}.jpg", quality=86)
    # 2) whole-image sheet: full / three-quarter length / no face (body, back views)
    br = [r for r in rows if r["shot"] in ("full", "three-quarter length", "no face") and not r["dup_of_approved"]]
    br.sort(key=lambda r: (r["group"], r["n"]))
    C, R, S = 8, 3, 240
    for si in range(0, len(br), C * R):
        sh = Image.new("RGB", (C * S, R * (int(S * 1.5) + 22)), "black"); d = ImageDraw.Draw(sh)
        for i, r in enumerate(br[si:si + C * R]):
            im = Image.open(loc[r["path"]]).convert("RGB"); im.thumbnail((S, int(S * 1.5)))
            x, y = (i % C) * S, (i // C) * (int(S * 1.5) + 22); sh.paste(im, (x + (S - im.width) // 2, y))
            d.text((x + 3, y + 3), r["n"], fill="yellow", font=FT(20, True), stroke_width=2, stroke_fill="black")
            d.text((x + 3, y + int(S * 1.5) + 3), f"{r['group'][:14]} sf{r['sf_mean5'] or '-'}", fill="yellow", font=FT(13))
        sh.save(f"{O}/sheets/full_{si // (C * R) + 1:02d}.jpg", quality=86)
    print("face sheets", math.ceil(len(fr) / 40), "full sheets", math.ceil(len(br) / 24), "faces", len(fr), "bodies", len(br))

def publish():
    from huggingface_hub import HfApi
    S = json.load(open(f"{HERE}/shortlist.json")); loc = {r["path"]: r for r in json.load(open(f"{O}/sources.json"))}
    rows = {r["n"]: r for r in csv.DictReader(open(f"{O}/scores.csv"))}
    D = f"{O}/pub"; shutil.rmtree(D, ignore_errors=True); os.makedirs(f"{D}/images"); man = []
    for it in S["items"]:
        r = rows[str(it["n"])]; src = loc[r["path"]]; name = f"S{it['n']:04d}__{r['group']}__{os.path.basename(r['path'])}"
        shutil.copy(src["local"], f"{D}/images/{name}")
        man.append(dict(file=name, **it, source_repo=src["repo"], source_path=src["path"], source_sha256=src["sha256"],
                        scores={k: r[k] for k in ["sf_mean5", "sf_min5", "sf_C14", "sf_C24", "eye_L", "eye_dE", "yaw", "shot", "face_px"]},
                        status="PROPOSED - pending owner approval"))
    json.dump(dict(status="PROPOSED shortlist - NOT FINAL", items=man, gaps=S.get("gaps")), open(f"{D}/shortlist.json", "w"), indent=1)
    shutil.copy(f"{O}/scores.csv", D); open(f"{D}/README.md", "w").write(
        "# Mira scan shortlist (2026-12-14) - PROPOSED, NOT FINAL\n\nByte-identical copies of earlier generated images (sources in shortlist.json). "
        "Originals untouched. Report: GitHub YuvSingh02/ai-influencer-flux identity/scan_2026-12-14/REPORT.md\n")
    os.makedirs(f"{D}/sheets"); [shutil.copy(p, f"{D}/sheets/") for p in glob.glob(f"{O}/shortlist_sheet*.jpg")]
    HfApi().upload_folder(folder_path=D, repo_id=F, path_in_repo="identity/scan_shortlist_2026-12-14", commit_message="scan shortlist (proposed)")
    print("uploaded", len(man))

if __name__ == "__main__":
    {"fetch": fetch, "score": score, "sheets": sheets, "publish": publish}[sys.argv[1]]()
