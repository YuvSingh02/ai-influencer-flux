"""Audit existing Mira datasets for a new LoRA training set (CPU only, no generation).

Sources (private HF): yuvraj1205/mira-lora v2/dataset_v2, v3/dataset_v3, v3/dataset_v3b (v3.1 gated set),
yuvraj1205/mira-flux-lora bank/mira/validation (Bank12, best + second seed).
Per image: identity = studio face gate (SFace mean vs the 40 approved v2 photos), head turn from YuNet landmarks,
shot size from face width, emotion / pose / camera height from captions (Bank12: from its run.json).
Usable = face >= 0.47 (dataset threshold, = worst approved v2 photo), or no face because it is a back view (owner's eye).

  python audit.py      # -> /workspace/audit/{report.json, coverage.md, sheet_*.jpg}
"""
import os, re, json, glob, shutil
import numpy as np
import qc
from mira2 import sheet

# duplicates (same file bytes in two sets, e.g. v3.1 reuses v3 images) are counted once, in the first set
A = "/workspace/audit"; T = os.environ.get("HF_TOKEN")
SRC = {"v2": ("yuvraj1205/mira-lora", "v2/dataset_v2/"), "v3": ("yuvraj1205/mira-lora", "v3/dataset_v3/"),
       "v3.1": ("yuvraj1205/mira-lora", "v3/dataset_v3b/"), "bank12": ("yuvraj1205/mira-flux-lora", "bank/mira/validation/")}
EMOS = {"laugh": "laughing", "big smile": "big smile", "soft smile": "soft smile", "smil": "smile", "serious": "serious",
        "surpris": "surprised", "angry": "angry", "sad": "sad", "playful": "playful", "dreamy": "dreamy", "shy": "shy",
        "eyes closed": "eyes closed", "talking": "talking", "neutral": "neutral", "happy": "happy"}
POSES = {"sitting": "sitting", "sits": "sitting", "seated": "sitting", "walk": "walking", "lying": "lying",
         "lean": "leaning", "stand": "standing", "mirror selfie": "mirror selfie", "selfie": "selfie"}
BANK12 = {1: ("front", "eye", "standing", "neutral"), 2: ("front", "eye", "sitting", "neutral"), 3: ("front", "eye", "", "neutral"),
          4: ("three-quarter", "eye", "standing", "neutral"), 5: ("side", "eye", "standing", "neutral"), 6: ("back", "eye", "standing", "neutral"),
          7: ("front", "low", "standing", "neutral"), 8: ("front", "high", "standing", "neutral"),
          9: ("front", "eye", "", "happy"), 10: ("front", "eye", "", "angry"), 11: ("front", "eye", "", "sad"), 12: ("front", "eye", "", "surprised")}

def fetch():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=T)
    for name, (repo, pre) in SRC.items():
        d = f"{A}/{name}"; os.makedirs(d, exist_ok=True)
        for f in [s.rfilename for s in api.model_info(repo).siblings if s.rfilename.startswith(pre) and "/." not in s.rfilename]:
            if f.lower().endswith((".png", ".jpg", ".txt", ".json")) and not os.path.exists(f"{d}/{os.path.basename(f)}"):
                shutil.copy(hf_hub_download(repo, f, token=T), f"{d}/{os.path.basename(f)}")

def face_geom(path):
    """(face width / image width, head turn ratio) from YuNet; turn = nose offset from eye centre / eye distance."""
    t = qc._tools(); cv2, det = t["cv2"], t["det"]
    img = cv2.imread(path); h, w = img.shape[:2]; det.setInputSize((w, h)); _, f = det.detect(img)
    if f is None or len(f) == 0: return None, None
    f = max(f, key=lambda r: r[2] * r[3]); re_, le, nose = f[4:6], f[6:8], f[8:10]
    ed = np.linalg.norm(le - re_) + 1e-6
    return float(f[2] / w), float(abs(nose[0] - (re_[0] + le[0]) / 2) / ed)

def classify(name, path, cap):
    size, turn = face_geom(path); r = qc.check(path, min_id=qc.ID_DATASET) if size else dict(id=None, ok=False, reason="no face")
    c = cap.lower()
    view = "back/no face" if size is None else ("front" if turn < 0.15 else "three-quarter" if turn < 0.45 else "side/profile")
    shot = "full body" if re.search(r"full.body|full.length|whole body|head to (feet|shoes|toe)", c) else \
           "medium" if re.search(r"half.body|waist.up|medium shot|mirror selfie", c) else \
           "close-up" if re.search(r"close.up|portrait|head.and.shoulders|selfie", c) else \
           ("unknown" if size is None else "close-up" if size > 0.25 else "medium" if size > 0.12 else "full body")
    height = "low" if re.search(r"low.angle|from below|looking up at her|camera near the ground", c) else \
             "high" if re.search(r"high.angle|from above|above her|elevated|aerial|looking down at her", c) else "eye"
    emo = next((v for k, v in EMOS.items() if k in c), "neutral/unlabelled")
    pose = next((v for k, v in POSES.items() if k in c), "unlabelled")
    if name == "bank12":
        i = int(os.path.basename(path)[:2]); v, height, pose, emo = BANK12[i]
        shot = "close-up" if i in (3, 9, 10, 11, 12) else "full body"
        view = v if size is not None or v == "back" else view
    usable = bool(r["ok"]) or (size is None and (view == "back" or "behind" in c))
    return dict(set=name, file=os.path.basename(path), face=r.get("id"), usable=usable, reason=r.get("reason"), view=view,
                shot=shot, height=height, emotion=emo, pose=pose, caption=cap[:200])

def main():
    import hashlib
    fetch(); rows = []; seen = {}
    for name in SRC:
        d = f"{A}/{name}"; capmap = {}
        if name == "bank12" and os.path.exists(f"{d}/run.json"):
            for s in json.load(open(f"{d}/run.json"))["shots"].values():
                for x in s["seeds"]: capmap[x["file"]] = x["prompt"]
        for p in sorted(glob.glob(f"{d}/*.png")):
            if os.path.basename(p) in ("sheet.png",): continue
            txt = p[:-4] + ".txt"; cap = open(txt).read() if os.path.exists(txt) else capmap.get(os.path.basename(p), "")
            h = hashlib.md5(open(p, "rb").read()).hexdigest()
            if h in seen: print("dup", name, os.path.basename(p), "=", seen[h]); continue
            seen[h] = f"{name}/{os.path.basename(p)}"
            rows.append(classify(name, p, cap)); print(rows[-1]["set"], rows[-1]["file"], rows[-1]["face"], rows[-1]["view"], rows[-1]["usable"], flush=True)
    json.dump(rows, open(f"{A}/report.json", "w"), indent=1)
    U = [r for r in rows if r["usable"]]
    def table(key):
        keys = sorted(set(r[key] for r in rows)); out = [f"| {key} | " + " | ".join(SRC) + " | usable total |", "|" + "---|" * (len(SRC) + 2)]
        for k in keys:
            out.append(f"| {k} | " + " | ".join(f"{sum(1 for r in U if r['set']==s and r[key]==k)}/{sum(1 for r in rows if r['set']==s and r[key]==k)}" for s in SRC)
                       + f" | **{sum(1 for r in U if r[key]==k)}** |")
        return "\n".join(out)
    md = [f"# Dataset audit\n\nUsable / total per set. Usable = face >= {qc.ID_DATASET} vs the 40 approved v2 photos, or a back view (owner's eye).\n",
          "| set | images | usable |", "|---|---|---|"] + [f"| {s} | {sum(1 for r in rows if r['set']==s)} | {sum(1 for r in U if r['set']==s)} |" for s in SRC]
    for k in ("view", "height", "shot", "emotion", "pose"): md += ["", f"## {k}", table(k)]
    open(f"{A}/coverage.md", "w").write("\n".join(md))
    for v in sorted(set(r["view"] for r in U)):     # one sheet per head view, usable images only
        g = [r for r in U if r["view"] == v]
        sheet([f"{A}/{r['set']}/{r['file']}" for r in g], f"{A}/sheet_{re.sub('[^a-z]', '_', v)}.jpg", cols=8, w=180,
              labels=[f"{r['set']} {r['file'][:8]} {r['face'] or '-'} {r['emotion'][:6]} {r['shot'][:5]}" for r in g])
    print("DONE", len(rows), "usable", len(U))

if __name__ == "__main__":
    main()
