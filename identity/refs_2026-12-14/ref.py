"""Mira core-identity reference check (read-only; no generation/training/new models).
Uses the audit copies in /workspace/audit2/src/V2 (from dataset/audit_2026-12-14/audit2.py) and the existing YuNet + SFace gate.
  python ref.py run     -> /workspace/refs/{ref_scores.csv, pairwise.csv, sheets/*.jpg}
  python ref.py upload  -> HF yuvraj1205/mira-flux-lora identity/refs_proposed_2026-12-14/
"""
import os, sys, csv, json, math, shutil, hashlib
import numpy as np, cv2

SRC = "/workspace/audit2/src/V2"; ONNX = "/workspace/onnx/"; O = "/workspace/refs"
C = dict(C01="001", C02="007", C03="011", C04="016", C05="022", C06="025", C07="052", C08="058", C09="062", C10="064",
         C11="069", C12="070", C13="072", C14="073", C15="080", C16="083", C17="092", C18="095", C19="097", C20="100",
         C21="104", C22="106", C23="112", C24="121", C25="123", C26="130", C27="132", C28="140", C29="144", C30="145",
         C31="151", C32="156", C33="157", C34="162", C35="163", C36="168", C37="172", C38="178", C39="181", C40="192")
PRIMARY = ["C24", "C02", "C14", "C01", "C03"]
EXTRA = {"C18": "body proportions", "C09": "side profile", "C34": "over-the-shoulder"}
REJECT = {"C06", "C07", "C15", "C16", "C29", "C32", "C33", "C36", "C39"}   # owner decisions (C33 moved from hold to reject)
HOLD = {"C35", "C38"}

det = cv2.FaceDetectorYN.create(ONNX + "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.6)
rec = cv2.FaceRecognizerSF.create(ONNX + "face_recognition_sface_2021dec.onnx", "")

def faces(img):
    det.setInputSize((img.shape[1], img.shape[0])); _, f = det.detect(img)
    return [] if f is None else sorted(f, key=lambda r: -r[2] * r[3])

def measure(cid):
    p = f"{SRC}/{C[cid]}.png"; img = cv2.imread(p); fs = faces(img); r = dict(cid=cid, file=f"V2/{C[cid]}.png", n_faces=len(fs))
    if not fs: return r, None, img, None
    f = fs[0]; r["det_score"] = round(float(f[14]), 3); r["face_px"] = int(f[2])
    re_, le, nose, rm, lm = f[4:6], f[6:8], f[8:10], f[10:12], f[12:14]
    ed = float(np.linalg.norm(le - re_)); ey = (re_[1] + le[1]) / 2; mx = (rm + lm) / 2
    r["yaw"] = round(abs(nose[0] - (re_[0] + le[0]) / 2) / ed, 3)
    r["roll"] = round(math.degrees(math.atan2(le[1] - re_[1], le[0] - re_[0])), 1)
    # geometry (5-point, scale-free; only meaningful when near frontal)
    r["g_eye_face"] = round(ed / f[2], 3)                      # eye distance / face-box width
    r["g_nose_eye"] = round((nose[1] - ey) / ed, 3)            # nose drop / eye distance
    r["g_mouth_eye"] = round((mx[1] - ey) / ed, 3)             # mouth drop / eye distance
    r["g_mouth_w"] = round(float(np.linalg.norm(lm - rm)) / ed, 3)   # mouth width / eye distance
    r["g_face_hw"] = round(f[3] / f[2], 3)                     # face box height / width
    # eye colour: median Lab of darker half of a disc around each eye (r = 0.16 * eye distance)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float); px = []; rr = max(3, int(0.16 * ed))
    for (x, y) in (re_, le):
        x, y = int(x), int(y); yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]; m = yy ** 2 + xx ** 2 <= rr * rr
        c = lab[max(0, y - rr):y + rr + 1, max(0, x - rr):x + rr + 1]
        if c.shape[:2] != m.shape: continue
        c = c[m]; px.append(c[c[:, 0] <= np.percentile(c[:, 0], 50)])
    if px:
        L, a, b = np.median(np.concatenate(px), 0); r.update(eye_L=round(L * 100 / 255, 1), eye_a=round(a - 128, 1), eye_b=round(b - 128, 1))
    # skin realism: fine-texture energy on two cheek patches (face crop resized to 256) + skin colour
    x, y, w, h = [int(v) for v in f[:4]]; crop = img[max(0, y):y + h, max(0, x):x + w]
    if crop.size:
        g = cv2.resize(crop, (256, 256)); s = 256 / w
        def pt(q): return int((q[0] - x) * s), int((q[1] - y) * s)
        hf, col = [], []
        for e, mc in ((re_, rm), (le, lm)):
            cx, cy = pt((e + mc) / 2); cx = int(cx + (pt(e)[0] - pt(nose)[0]) * 0.25); P = 14
            patch = g[max(0, cy - P):cy + P, max(0, cx - P):cx + P]
            if patch.shape[0] < 10 or patch.shape[1] < 10: continue
            l = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)[:, :, 0].astype(float)
            hf.append(float(np.std(l - cv2.GaussianBlur(l, (0, 0), 2)))); col.append(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0))
        if hf: r["skin_hf"] = round(float(np.mean(hf)), 2)
        if col: c = np.mean(col, 0); r.update(skin_L=round(c[0] * 100 / 255, 1), skin_a=round(c[1] - 128, 1), skin_b=round(c[2] - 128, 1))
        gg = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY); r["sharp_face"] = round(float(cv2.Laplacian(gg, cv2.CV_64F).var()), 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); r["clip_hi"] = round(float((gray >= 250).mean() * 100), 2); r["clip_lo"] = round(float((gray <= 5).mean() * 100), 2)
    r["w"], r["h"] = img.shape[1], img.shape[0]
    return r, rec.feature(rec.alignCrop(img, f)), img, f

def run():
    os.makedirs(f"{O}/sheets", exist_ok=True); R, E, F = {}, {}, {}
    for cid in C:
        r, e, img, f = measure(cid); R[cid] = r; F[cid] = (img, f)
        if e is not None: E[cid] = e
    sim = lambda a, b: float(rec.match(E[a], E[b], cv2.FaceRecognizerSF_FR_COSINE))
    # pairwise between primaries
    pw = [[round(sim(a, b), 3) if a != b else "" for b in PRIMARY] for a in PRIMARY]
    with open(f"{O}/pairwise.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow([""] + PRIMARY); [w.writerow([a] + row) for a, row in zip(PRIMARY, pw)]
    # each image vs the primaries (self excluded)
    for cid, r in R.items():
        if cid not in E: continue
        s = {p: sim(cid, p) for p in PRIMARY if p != cid}
        r["sf_mean5"] = round(float(np.mean(list(s.values()))), 3); r["sf_min5"] = round(min(s.values()), 3); r["sf_max5"] = round(max(s.values()), 3)
        for p, v in s.items(): r["sf_" + p] = round(v, 3)
    # references' own distribution -> z-scores for geometry / eye / skin (frontal only for geometry)
    refv = lambda k: np.array([R[p][k] for p in PRIMARY if k in R[p]], float)
    G = ["g_eye_face", "g_nose_eye", "g_mouth_eye", "g_mouth_w", "g_face_hw"]
    allfront = [R[c] for c in R if R[c].get("yaw", 9) < 0.15]
    for k in G + ["skin_hf", "sharp_face"]:
        v = np.array([x[k] for x in allfront if k in x], float); med = float(np.median(refv(k))); sd = float(np.std(v)) + 1e-6
        for r in R.values():
            if k in r: r["z_" + k] = round((r[k] - med) / sd, 2)
    eye_med = np.median(np.stack([[R[p]["eye_L"], R[p]["eye_a"], R[p]["eye_b"]] for p in PRIMARY]), 0)
    skin_med = np.median(np.stack([[R[p]["skin_L"], R[p]["skin_a"], R[p]["skin_b"]] for p in PRIMARY]), 0)
    for r in R.values():
        if "eye_L" in r: r["eye_dE5"] = round(float(np.linalg.norm(np.array([r["eye_L"], r["eye_a"], r["eye_b"]]) - eye_med)), 1)
        if "skin_L" in r: r["skin_dE5"] = round(float(np.linalg.norm(np.array([r["skin_L"], r["skin_a"], r["skin_b"]]) - skin_med)), 1)
        geo = [abs(r["z_" + k]) for k in G if "z_" + k in r]
        r["geo_dev"] = round(float(np.mean(geo)), 2) if geo and r.get("yaw", 9) < 0.15 else ""
        cid = r["cid"]
        r["role"] = "PRIMARY" if cid in PRIMARY else ("EXTRA: " + EXTRA[cid] if cid in EXTRA else "")
        r["owner"] = "REJECT" if cid in REJECT else ("HOLD" if cid in HOLD else "")
    keys = ["cid", "file", "role", "owner", "sf_mean5", "sf_min5", "sf_max5"] + ["sf_" + p for p in PRIMARY] + \
           ["n_faces", "det_score", "face_px", "yaw", "roll", "geo_dev"] + G + ["z_" + k for k in G] + \
           ["eye_L", "eye_a", "eye_b", "eye_dE5", "skin_hf", "z_skin_hf", "skin_L", "skin_a", "skin_b", "skin_dE5", "sharp_face", "z_sharp_face", "clip_hi", "clip_lo", "w", "h"]
    with open(f"{O}/ref_scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore"); w.writeheader(); [w.writerow(R[c]) for c in C]
    json.dump(dict(eye_ref_Lab=eye_med.round(1).tolist(), skin_ref_Lab=skin_med.round(1).tolist(), pairwise=dict(zip(PRIMARY, pw))), open(f"{O}/ref_stats.json", "w"), indent=1)
    # sheets: references (full + face crop), and all faces with numbers
    from PIL import Image, ImageDraw, ImageFont
    FT = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)
    def crop(cid, pad=0.35):
        img, f = F[cid]
        if f is None: return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        x, y, w, h = [int(v) for v in f[:4]]; m = int(pad * w)
        return Image.fromarray(cv2.cvtColor(img[max(0, y - m):y + h + m, max(0, x - m):x + w + m], cv2.COLOR_BGR2RGB))
    refs = PRIMARY + list(EXTRA); S = 360
    sh = Image.new("RGB", (len(refs) * S, 2 * S + 110), "black"); d = ImageDraw.Draw(sh)
    d.text((10, 10), "Proposed Mira references (NOT final) - top: full image, bottom: face", fill="white", font=FT(26, True))
    for i, cid in enumerate(refs):
        full = Image.fromarray(cv2.cvtColor(F[cid][0], cv2.COLOR_BGR2RGB)); full.thumbnail((S, S)); sh.paste(full, (i * S + (S - full.width) // 2, 50))
        sh.paste(crop(cid).resize((S, S)), (i * S, 50 + S))
        d.text((i * S + 8, 56), cid, fill="yellow", font=FT(30, True), stroke_width=3, stroke_fill="black")
        d.text((i * S + 6, 56 + 2 * S + 6), (R[cid]["role"] or "")[:28] + f"  sf {R[cid].get('sf_mean5', '-')}", fill="yellow", font=FT(18))
    sh.save(f"{O}/sheets/references.jpg", quality=90)
    order = sorted([c for c in C if c not in PRIMARY], key=lambda c: -(R[c].get("sf_mean5") or 0)); Cn, S = 7, 256
    sh = Image.new("RGB", (Cn * S, ((len(order) + Cn - 1) // Cn) * (S + 52) + 50), "black"); d = ImageDraw.Draw(sh)
    d.text((10, 10), "Other V2 candidates vs 5 primaries, sorted by SFace mean (red = owner reject, orange = hold)", fill="white", font=FT(22, True))
    for i, cid in enumerate(order):
        x, y = (i % Cn) * S, 50 + (i // Cn) * (S + 52); sh.paste(crop(cid).resize((S, S)), (x, y)); r = R[cid]
        colr = "red" if cid in REJECT else ("orange" if cid in HOLD else "yellow")
        d.text((x + 6, y + 6), cid, fill=colr, font=FT(26, True), stroke_width=3, stroke_fill="black")
        d.text((x + 4, y + S + 4), f"sf {r.get('sf_mean5', '-')} yaw {r.get('yaw', '-')}", fill=colr, font=FT(17))
        d.text((x + 4, y + S + 26), f"geo {r.get('geo_dev', '-')} eye {r.get('eye_dE5', '-')} skin {r.get('z_skin_hf', '-')}", fill=colr, font=FT(17))
    sh.save(f"{O}/sheets/others_by_similarity.jpg", quality=90)
    print("pairwise", json.dumps(dict(zip(PRIMARY, pw))))
    for c in C: print(c, {k: R[c].get(k) for k in ["role", "owner", "sf_mean5", "sf_min5", "yaw", "geo_dev", "eye_dE5", "z_skin_hf", "skin_dE5", "z_sharp_face", "clip_hi", "n_faces"]})

def upload():
    from huggingface_hub import HfApi
    D = f"{O}/hf"; shutil.rmtree(D, ignore_errors=True); os.makedirs(f"{D}/images")
    src = {s["file"]: s for s in json.load(open("/workspace/audit2/sources.json")) if s["set"] == "V2"}
    man = []
    for cid in PRIMARY + list(EXTRA):
        f = f"{C[cid]}.png"; p = f"{SRC}/{f}"; name = f"{cid}__V2_{f}"; shutil.copy(p, f"{D}/images/{name}")
        s = src[f]; h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        assert s["sha256"] in (None, h), "hash mismatch " + f
        man.append(dict(cid=cid, file=name, role="PRIMARY face reference" if cid in PRIMARY else "EXTRA: " + EXTRA[cid],
                        source_repo=s["repo"], source_path=s["path"], source_revision=s["revision"], source_sha256=h,
                        status="PROPOSED - pending owner approval"))
    json.dump(dict(status="PROPOSED reference set - NOT FINAL, owner approval needed", images=man), open(f"{D}/references.json", "w"), indent=1)
    for f in ["ref_scores.csv", "pairwise.csv", "ref_stats.json"]: shutil.copy(f"{O}/{f}", f"{D}/{f}")
    os.makedirs(f"{D}/sheets"); [shutil.copy(p, f"{D}/sheets/") for p in [f"{O}/sheets/references.jpg", f"{O}/sheets/others_by_similarity.jpg"]]
    open(f"{D}/README.md", "w").write("# Mira core identity - PROPOSED reference set (2026-12-14)\n\n**NOT FINAL.** Owner approval needed. "
        "5 primary face references (C24, C02, C14, C01, C03) + extras C18 (body), C09 (profile), C34 (over-the-shoulder). "
        "Images are byte-identical copies of the V2 sources (see references.json). Report: GitHub YuvSingh02/ai-influencer-flux identity/refs_2026-12-14/.\n")
    HfApi().upload_folder(folder_path=D, repo_id="yuvraj1205/mira-flux-lora", path_in_repo="identity/refs_proposed_2026-12-14",
                          commit_message="proposed Mira reference set (not final)")
    print("uploaded", len(man))

if __name__ == "__main__":
    {"run": run, "upload": upload}[sys.argv[1]]()
