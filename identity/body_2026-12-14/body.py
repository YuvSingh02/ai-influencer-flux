"""Mira body-consistency review (read-only; no generation/training/new models; no pose model).
Body landmarks are placed BY EYE on grid overlays (annotations.json), because no pose model may be downloaded.
Only the existing YuNet face detector is used, to get the face box as the size unit.
  python body.py approve   -> HF identity/refs_approved_2026-12-14/ (the 8 owner-approved identity refs)
  python body.py prep      -> /workspace/body/grid/*.jpg  (image + 5% grid + face box) and faces.json
  python body.py measure   -> /workspace/body/{body_scores.csv, overlays/, sheets/}  (from annotations.json)
  python body.py upload    -> HF identity/body_refs_proposed_2026-12-14/
"""
import os, sys, json, csv, shutil, hashlib
import numpy as np, cv2

SRC = "/workspace/audit2/src/V2"; ONNX = "/workspace/onnx/"; O = "/workspace/body"; HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "yuvraj1205/mira-flux-lora"
C = dict(C01="001", C02="007", C03="011", C04="016", C05="022", C06="025", C07="052", C08="058", C09="062", C10="064",
         C11="069", C12="070", C13="072", C14="073", C15="080", C16="083", C17="092", C18="095", C19="097", C20="100",
         C21="104", C22="106", C23="112", C24="121", C25="123", C26="130", C27="132", C28="140", C29="144", C30="145",
         C31="151", C32="156", C33="157", C34="162", C35="163", C36="168", C37="172", C38="178", C39="181", C40="192")
REJECT = {"C06", "C07", "C15", "C16", "C29", "C32", "C33", "C35", "C36", "C39"}
HOLD = {"C25", "C30", "C26", "C08"}
APPROVED_REFS = {"C24": "primary face", "C02": "primary face", "C14": "primary face", "C01": "primary face", "C03": "primary face",
                 "C18": "body proportions", "C09": "side profile", "C34": "over-the-shoulder"}
ACTIVE = [c for c in C if c not in REJECT and c not in HOLD]   # 26 approved/retained candidates

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

def _src():
    return {s["file"]: s for s in json.load(open("/workspace/audit2/sources.json")) if s["set"] == "V2"}

def approve():
    from huggingface_hub import HfApi
    D = f"{O}/approved"; shutil.rmtree(D, ignore_errors=True); os.makedirs(f"{D}/images"); src = _src(); man = []
    for cid, role in APPROVED_REFS.items():
        f = f"{C[cid]}.png"; p = f"{SRC}/{f}"; name = f"{cid}__V2_{f}"; shutil.copy(p, f"{D}/images/{name}"); h = sha(p)
        assert src[f]["sha256"] in (None, h)
        man.append(dict(cid=cid, role=role, file=name, source_repo=src[f]["repo"], source_path=src[f]["path"],
                        source_revision=src[f]["revision"], source_sha256=h, status="APPROVED by owner 2026-12-14"))
    st = dict(approved_refs=man, decisions=dict(reject=sorted(REJECT), hold=sorted(HOLD), retained=["C38"]),
              note="Identity references approved. Training dataset NOT final.")
    json.dump(st, open(f"{D}/approved_refs.json", "w"), indent=1)
    open(f"{D}/README.md", "w").write("# Mira identity references - APPROVED (owner, 2026-12-14)\n\n"
        "Primary face: C24, C02, C14, C01, C03. Body: C18. Side profile: C09. Over-the-shoulder: C34.\n"
        "Byte-identical copies of V2 sources (see approved_refs.json). Decisions: reject C06 C07 C15 C16 C29 C32 C33 C35 C36 C39; "
        "hold C08 C25 C26 C30; C38 retained. The training dataset is NOT final.\n")
    HfApi().upload_folder(folder_path=D, repo_id=REPO, path_in_repo="identity/refs_approved_2026-12-14", commit_message="approved identity refs")
    print("approved uploaded", len(man))

def face(img):
    det = cv2.FaceDetectorYN.create(ONNX + "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.6)
    det.setInputSize((img.shape[1], img.shape[0])); _, f = det.detect(img)
    return None if f is None else max(f, key=lambda r: r[2] * r[3])

def prep():
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(f"{O}/grid", exist_ok=True); FT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15); faces = {}
    for cid in ACTIVE:
        img = cv2.imread(f"{SRC}/{C[cid]}.png"); f = face(img); H, W = img.shape[:2]
        faces[cid] = None if f is None else dict(x=float(f[0] / W), y=float(f[1] / H), w=float(f[2] / W), h=float(f[3] / H),
                                                  chin_y=float((f[1] + f[3]) / H), W=W, H=H)
        im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize((1024, 1280)); d = ImageDraw.Draw(im)
        for i in range(1, 20):   # 5% grid: thin lines, labels on both edges
            x = int(1024 * i / 20); y = int(1280 * i / 20); col = (0, 255, 255) if i % 2 == 0 else (255, 255, 0)
            d.line([(x, 0), (x, 1280)], fill=col, width=1); d.line([(0, y), (1024, y)], fill=col, width=1)
            d.text((x + 2, 2), str(i * 5), fill=col, font=FT, stroke_width=2, stroke_fill="black")
            d.text((2, y + 2), str(i * 5), fill=col, font=FT, stroke_width=2, stroke_fill="black")
        if f is not None:
            fx, fy, fw, fh = f[0] / W * 1024, f[1] / H * 1280, f[2] / W * 1024, f[3] / H * 1280
            d.rectangle([fx, fy, fx + fw, fy + fh], outline=(255, 0, 0), width=3)
        d.text((40, 1250), cid, fill=(255, 0, 0), font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28), stroke_width=3, stroke_fill="black")
        im.save(f"{O}/grid/{cid}.jpg", quality=85)
    json.dump(faces, open(f"{O}/faces.json", "w"), indent=1); print("grids", len(faces))

def measure():
    """annotations.json: {cid: {"shoulder": [xl, xr, y], "waist": [xl, xr, y], "hip": [xl, xr, y], "crotch_y": y, "knee_y": y, ...}} in % of image."""
    from PIL import Image, ImageDraw, ImageFont
    A = json.load(open(f"{HERE}/annotations.json")); F = json.load(open(f"{O}/faces.json"))
    os.makedirs(f"{O}/overlays", exist_ok=True); rows = []
    for cid, a in A.items():
        if cid.startswith("_"): continue
        f = F[cid]; W, H = f["W"], f["H"]; fw = f["w"] * W; fh = f["h"] * H; chin = f["chin_y"] * H
        px = lambda k: None if k not in a else ((a[k][1] - a[k][0]) / 100 * W)
        r = dict(cid=cid, clothing=a.get("clothing", ""), camera=a.get("camera", ""), face_w_px=round(fw), face_h_px=round(fh))
        sw, ww, hw = px("shoulder"), px("waist"), px("hip")
        if sw: r["shoulder_over_face_w"] = round(sw / fw, 2)
        if sw and ww: r["waist_over_shoulder"] = round(ww / sw, 2)
        if sw and hw: r["hip_over_shoulder"] = round(hw / sw, 2)
        if ww and hw: r["waist_over_hip"] = round(ww / hw, 2)
        if "waist" in a and "shoulder" in a: r["shoulder_to_waist_over_face_h"] = round((a["waist"][2] - a["shoulder"][2]) / 100 * H / fh, 2)
        if "hip" in a and "waist" in a: r["waist_to_hip_over_face_h"] = round((a["hip"][2] - a["waist"][2]) / 100 * H / fh, 2)
        if "shoulder" in a: r["chin_to_shoulder_over_face_h"] = round((a["shoulder"][2] / 100 * H - chin) / fh, 2)
        if "upper_arm" in a: r["upper_arm_over_face_w"] = round((a["upper_arm"][1] - a["upper_arm"][0]) / 100 * W / fw, 2)
        r["valid"] = a.get("valid", ""); r["note"] = a.get("note", ""); rows.append(r)
        im = Image.open(f"{SRC}/{C[cid]}.png").convert("RGB"); d = ImageDraw.Draw(im); colr = dict(shoulder=(0, 255, 0), waist=(255, 0, 255), hip=(0, 160, 255), upper_arm=(255, 200, 0))
        for k, c in colr.items():
            if k in a:
                xl, xr, y = a[k]; d.line([(xl / 100 * W, y / 100 * H), (xr / 100 * W, y / 100 * H)], fill=c, width=6)
        d.rectangle([f["x"] * W, f["y"] * H, (f["x"] + f["w"]) * W, (f["y"] + f["h"]) * H], outline=(255, 0, 0), width=4)
        im.thumbnail((900, 900)); im.save(f"{O}/overlays/{cid}.jpg", quality=85)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "cid", k))
    with open(f"{O}/body_scores.csv", "w", newline="") as fh_:
        w = csv.DictWriter(fh_, keys); w.writeheader(); w.writerows(rows)
    # overlay sheet
    from PIL import Image as I2
    ims = [I2.open(f"{O}/overlays/{r['cid']}.jpg") for r in rows]; S = 420; Cn = 5
    sh = I2.new("RGB", (Cn * S, ((len(ims) + Cn - 1) // Cn) * (S + 30) + 40), "black"); d = ImageDraw.Draw(sh)
    FT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    d.text((10, 8), "Body measurements by eye: green shoulders, magenta waist, blue hips, red = face box (unit)", fill="white", font=FT)
    for i, (r, im) in enumerate(zip(rows, ims)):
        im = im.copy(); im.thumbnail((S, S)); x, y = (i % Cn) * S, 40 + (i // Cn) * (S + 30); sh.paste(im, (x + (S - im.width) // 2, y))
        d.text((x + 6, y + S + 4), f"{r['cid']} s/f {r.get('shoulder_over_face_w', '-')} w/s {r.get('waist_over_shoulder', '-')} h/s {r.get('hip_over_shoulder', '-')}", fill="yellow", font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16))
    os.makedirs(f"{O}/sheets", exist_ok=True); sh.save(f"{O}/sheets/body_overlays.jpg", quality=88)
    for r in rows: print(r)

def upload():
    from huggingface_hub import HfApi
    A = json.load(open(f"{HERE}/annotations.json")); sel = A["_selected"]; D = f"{O}/hf"; shutil.rmtree(D, ignore_errors=True)
    os.makedirs(f"{D}/images"); os.makedirs(f"{D}/overlays"); src = _src(); man = []
    for cid, role in sel.items():
        f = f"{C[cid]}.png"; p = f"{SRC}/{f}"; name = f"{cid}__V2_{f}"; shutil.copy(p, f"{D}/images/{name}"); h = sha(p)
        assert src[f]["sha256"] in (None, h)
        if os.path.exists(f"{O}/overlays/{cid}.jpg"): shutil.copy(f"{O}/overlays/{cid}.jpg", f"{D}/overlays/{cid}.jpg")
        man.append(dict(cid=cid, role=role, file=name, source_repo=src[f]["repo"], source_path=src[f]["path"], source_revision=src[f]["revision"],
                        source_sha256=h, status="PROPOSED body reference - pending owner approval"))
    json.dump(dict(status="PROPOSED - NOT FINAL", images=man), open(f"{D}/body_refs.json", "w"), indent=1)
    shutil.copy(f"{O}/body_scores.csv", D); shutil.copy(f"{HERE}/annotations.json", D); os.makedirs(f"{D}/sheets"); shutil.copy(f"{O}/sheets/body_overlays.jpg", f"{D}/sheets/")
    open(f"{D}/README.md", "w").write("# Mira body references - PROPOSED (2026-12-14)\n\nNOT FINAL, owner approval needed. Byte-identical V2 copies "
        "(body_refs.json). Measurements by eye on grid overlays (annotations.json, body_scores.csv). Report: GitHub YuvSingh02/ai-influencer-flux identity/body_2026-12-14/REPORT.md\n")
    HfApi().upload_folder(folder_path=D, repo_id=REPO, path_in_repo="identity/body_refs_proposed_2026-12-14", commit_message="proposed body refs (not final)")
    print("uploaded", len(man))

if __name__ == "__main__":
    {"approve": approve, "prep": prep, "measure": measure, "upload": upload}[sys.argv[1]]()
