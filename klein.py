"""Mira on FLUX 3 Image Klein (5.6B, FLUX Kommunity Licence: free commercial use under US$5M revenue).

Klein takes up to 10 reference images. Mira's real approved photos go in as references, so her face comes from
her photos, not from a prompt. This replaces a face adapter (PuLID / InstantID) and needs no InsightFace.

  python klein.py refs                  # pick the reference photos (most typical Mira faces + one full body)
  python klein.py bench K_face          # the 20 benchmark shots, head-crop refs (K_ref = whole photos) (same as v5/bench.py) -> bench/K_ref
  python klein.py dataset 150           # angle x emotion candidates -> dataset_k/cand (gated) + review sheets
  python klein.py select                # keep passing candidates -> dataset_k/train (images + captions)

Every image: safety gate (NudeNet) -> face gate (SFace vs the 40 approved photos). Shared code: ai-influencer-studio.
"""
import sys, os, json, glob, random, shutil
_args = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np
import mira3 as m, qc, bench
from mira2 import post, sheet

W = m.W; INP = m.INP; B = bench.B
UNET, CLIP, VAE = "flux3-image-klein-bf16.safetensors", "qwen3vl_4b_bf16.safetensors", "flux2-vae.safetensors"
STEPS = 16                                   # distilled Klein: 4-16 steps, cfg 1 (BFL template)
REF_FILE = W + "/klein_refs.json"
ID = "the same woman as in the reference images: same face shape, same blunt straight bangs, same freckles, same hair colour and length, same body"
# Dec 11: "slim natural figure" here made Klein draw her thinner than the approved photos (owner noticed) - body words removed.

# ------------------------------------------------------------------ workflow
def klein_wf(prompt, prefix, refs, w=1024, h=1280, seed=None, steps=STEPS, loras=(), unet=UNET):
    """Text-to-image with reference photos (ComfyUI native nodes, same graph as BFL's mi2i template, no prompt upsampler)."""
    seed = seed or random.randint(1, 10**12)
    wf = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
          "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "flux3", "device": "default"}},
          "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
          "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
          "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
          "8": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
          "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
          "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}}}
    pos, neg = ["6", 0], ["7", 0]
    if refs:
        rm = {"positive": pos, "negative": neg, "vae": ["3", 0], "resolution": "resize", "resolution.megapixels": 1.0}
        for k, r in enumerate(refs):
            wf[f"R{k}"] = {"class_type": "LoadImage", "inputs": {"image": r}}; rm[f"images.image{k}"] = [f"R{k}", 0]
        wf["RM"] = {"class_type": "ReferenceMultiLatent", "inputs": rm}; pos, neg = ["RM", 0], ["RM", 1]
    mo = ["1", 0]
    for i, (name, wt) in enumerate(loras):
        k = f"L{i}"; wf[k] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": mo, "lora_name": name, "strength_model": wt}}; mo = [k, 0]
    sh = float(np.log(steps))                # template: max_shift = base_shift = log(steps)
    wf["5"] = {"class_type": "ModelSamplingFlux", "inputs": {"model": mo, "max_shift": sh, "base_shift": sh, "width": w, "height": h}}
    wf["9"] = {"class_type": "KSampler", "inputs": {"model": ["5", 0], "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "euler",
                                                    "scheduler": "simple", "positive": pos, "negative": neg, "latent_image": ["8", 0], "denoise": 1.0}}
    return wf

# ------------------------------------------------------------------ reference photos
def refs(n_face=3):
    """The n most typical approved faces (highest mean similarity to the other 39) + the most typical full-body photo."""
    t = qc._tools(); cv2, rec = t["cv2"], t["rec"]; base = sorted(glob.glob(W + "/base/*.png"))
    emb = [qc._embed(p) for p in base]
    ok = [(p, e, px) for p, (e, px) in zip(base, emb) if e is not None]
    score = {p: float(np.mean([rec.match(e, f, cv2.FaceRecognizerSF_FR_COSINE) for q, f, _ in ok if q != p])) for p, e, _ in ok}
    by = sorted(ok, key=lambda x: -score[x[0]])
    picks = [p for p, _, px in by if px >= 150][:n_face]                       # clear faces
    body = sorted([x for x in ok if x[0] not in picks], key=lambda x: x[2])[:1]   # smallest face = most of her body visible
    body = [p for p, _, _ in body]
    names, crops = [], []
    for k, p in enumerate(picks + body):
        nm = f"kref_{k}_{os.path.basename(p)}"; shutil.copy(p, f"{INP}/{nm}"); names.append(nm)
        crops.append(face_crop(p, f"kface_{k}_{os.path.basename(p)}") if p in picks else on_white(p, f"kbody_{k}_{os.path.basename(p)}"))
    json.dump(dict(refs=names, faces=crops, src=picks + body, scores={os.path.basename(p): round(score[p], 3) for p in picks + body}),
              open(REF_FILE, "w"), indent=1)
    print("REFS", names, crops); return names

def face_crop(path, name, margin=0.9):
    """Head-and-hair crop of a reference photo. Dec 11 test: whole photos as references made Klein copy their selfie
    framing and backgrounds (gym behind her in 5/20 shots); a head crop gives only the identity."""
    cv2 = qc._tools()["cv2"]; img = cv2.imread(path); h, w = img.shape[:2]
    det = qc._T["det"]; det.setInputSize((w, h)); _, f = det.detect(img)
    x, y, fw, fh = [int(v) for v in max(f, key=lambda r: r[2] * r[3])[:4]]
    m_ = int(max(fw, fh) * margin); x0, y0 = max(0, x - m_), max(0, y - int(m_ * 1.2)); x1, y1 = min(w, x + fw + m_), min(h, y + fh + int(m_ * 0.8))
    tmp = f"/tmp/{name}"; cv2.imwrite(tmp, img[y0:y1, x0:x1])
    return on_white(tmp, name)   # Dec 11: the crop's gym background + cream top were copied into every close-up

def on_white(path, name):
    """Her full-body photo cut out onto plain white (BiRefNet). Dec 11: the whole body photo made Klein copy its gym
    background into every emotion shot; on white it gives only her figure."""
    import cv2
    from mira4 import person_mask
    img = cv2.imread(path); mk = person_mask(path, "kcut_" + name.split(".")[0]).astype(np.float32)[..., None] / 255.0
    cv2.imwrite(f"{INP}/{name}", (img * mk + 255 * (1 - mk)).astype(np.uint8)); return name

def load_faces():
    j = json.load(open(REF_FILE)) if os.path.exists(REF_FILE) else {}
    if "faces" not in j: refs(); j = json.load(open(REF_FILE))
    return j["faces"]

def load_refs():
    return json.load(open(REF_FILE))["refs"] if os.path.exists(REF_FILE) else refs()

def prompt(shot, emo, outfit, place, light):
    modest = "" if "bikini" in outfit else " with a modest neckline"
    return (f"{ID}. {shot}, her expression clearly and strongly shows {m.EMOTIONS.get(emo, emo)}, wearing {outfit}{modest}, {place}, {light}. "
            f"New photo: new pose, new outfit, new place; only her identity comes from the references. {m.PHONE}")

def make(pr, prefix, dst, w, h, seed, rf, tries=3, **kw):
    """Generate with the safety gate (exposed nudity is never kept). Returns True if a safe image was written to dst."""
    wf = klein_wf(pr, prefix, rf, w=w, h=h, seed=seed, **kw)
    for t in range(tries):
        if t: wf["9"]["inputs"]["seed"] += 1000
        shutil.copy(post(wf)[0], dst); sf = qc.safety(dst)
        if sf["ok"]: return True
        print("  SAFETY reject", dst, sf["reason"], flush=True); os.remove(dst)
    return False

# ------------------------------------------------------------------ benchmark (same 20 shots / seeds / metrics as v5/bench.py)
def run_bench(name="K_ref", n_refs=4):
    """K_ref = whole reference photos, K_face = head crops of the same photos."""
    d = f"{B}/{name}"; os.makedirs(d, exist_ok=True); rf = (load_faces() if name.startswith("K_face") else load_refs())[:int(n_refs)]
    rows, files, labels = [], [], []
    for i, (sh, emo, o, pl, li, fr) in enumerate(bench.SHOTS):
        w, h = bench.SIZE[fr]; dst = f"{d}/{i:02d}.png"
        if not make(prompt(sh, emo, o + bench.CLOTHED, pl, li), f"infl/bench/{name}_{i:02d}", dst, w, h, 9000 + i, rf): continue
        r = qc.check(dst); row = dict(i=i, emo=emo, framing=fr, id=r["id"], face_ok=r["ok"], reason=r["reason"], sharp=bench.bg_sharpness(dst, f"{name}_{i}"))
        rows.append(row); files.append(dst); labels.append("%02d %s %.2f" % (i, emo[:7], r["id"] or 0))
        print("  %s %02d id %s sharp %s" % (name, i, r["id"], row["sharp"] and round(row["sharp"])), flush=True)
    ids = [r["id"] or 0 for r in rows]; sh_ = [r["sharp"] for r in rows if r["sharp"]]
    met = dict(variant=name, refs=rf, face_mean=round(float(np.mean(ids)), 3), face_pass=round(float(np.mean([r["face_ok"] for r in rows])), 2),
               variety=bench.variety(files), sharp_median=round(float(np.median(sh_)), 1) if sh_ else None, n=len(rows), rows=rows)
    json.dump(met, open(f"{d}/metrics.json", "w"), indent=1); sheet(files, f"{d}/sheet.jpg", cols=5, w=240, labels=labels)
    print("RESULT", {k: v for k, v in met.items() if k != "rows"})

# ------------------------------------------------------------------ dataset: every angle x every emotion
ANGLES = [   # (camera description, framing) - what the v2 dataset was missing
    ("close-up portrait facing the camera straight on", "close"),
    ("close-up portrait, three-quarter view, her face turned to her left", "close"),
    ("close-up portrait, three-quarter view, her face turned to her right", "close"),
    ("close-up portrait, exact side profile", "close"),
    ("front-camera selfie, arm extended, phone held high above her face (high angle looking down at her)", "close"),
    ("front-camera selfie, phone held low below her chin (low angle looking up at her)", "close"),
    ("half-body photo taken from a low angle, camera at her waist pointing up", "half"),
    ("half-body photo taken from a high angle, camera above her pointing down", "half"),
    ("half-body photo from behind, she looks back over her shoulder at the camera", "half"),
    ("half-body mirror selfie, her face fully visible next to the phone", "half"),
    ("full-length photo from 4 meters away, her whole body visible from head to feet, facing the camera", "full"),
    ("full-length photo, side view, she walks past the camera, her whole body visible", "full"),
    ("full-length photo from a low angle, camera near the ground, her whole body visible", "full"),
    ("full-length photo, she sits on steps, her whole body visible", "full"),
]
EMOS = ["neutral", "soft smile", "big smile", "laughing", "serious", "surprised", "playful", "dreamy", "shy", "talking", "eyes closed"]
OUTFITS = ["a white t-shirt and jeans", "a cream knit sweater", "a black turtleneck", "a denim jacket over a white tee", "a yellow sundress",
           "a grey hoodie", "a striped Breton top", "a white button-up shirt", "a red knit sweater", "a pastel floral midi dress",
           "a beige trench coat over a cream sweater", "a black leather jacket over a grey tee", "a green ribbed top and wide-leg trousers",
           "a matching grey gym set", "an oversized burgundy sweatshirt", "a light blue linen shirt and white shorts"]
PLACES = [("in a busy coffee shop", "warm indoor light"), ("on a city sidewalk", "overcast daylight"), ("in a park in autumn", "golden hour sun"),
          ("in her bedroom", "soft window light"), ("on a beach boardwalk", "bright afternoon sun"), ("in a bookstore", "warm lamp light"),
          ("on a rooftop terrace", "blue hour"), ("at a train station", "fluorescent light"), ("in a flower market", "bright daylight"),
          ("on a street at night", "neon street lights"), ("in a living room", "warm lamp light"), ("in an old town square", "soft overcast daylight")]
DK = W + "/dataset_k"

def dataset(n=150, seed=51, refs_kind="faces"):
    """Every angle gets every emotion at least once (14 x 11 = 154 combos, shuffled); outfits/places rotate."""
    rnd = random.Random(int(seed)); rf = load_faces() if refs_kind == "faces" else load_refs(); os.makedirs(DK + "/cand", exist_ok=True)
    combos = [(a, e) for a in range(len(ANGLES)) for e in EMOS]; rnd.shuffle(combos)
    mp = DK + "/meta.json"; meta = json.load(open(mp)) if os.path.exists(mp) else {}
    for k, (a, emo) in enumerate(combos[:int(n)]):
        key = f"k{k:03d}"
        if key in meta: continue
        shot, fr = ANGLES[a]; o = rnd.choice(OUTFITS); pl, li = rnd.choice(PLACES); w, h = bench.SIZE[fr]
        dst = f"{DK}/cand/{key}.png"
        if not make(prompt(shot, emo, o, pl, li), f"infl/dk/{key}", dst, w, h, rnd.randint(1, 10**9), rf): continue
        r = qc.check(dst, min_id=qc.ID_DATASET)
        meta[key] = dict(angle=a, shot=shot, framing=fr, emo=emo, outfit=o, place=pl, light=li, id=r["id"], ok=r["ok"], reason=r["reason"])
        json.dump(meta, open(mp, "w"), indent=1); print("  %s a%02d %-10s id %s %s" % (key, a, emo, r["id"], r["reason"]), flush=True)
    report()

def angletest(name="K_angles", emos="neutral,big smile"):
    """Every camera angle in ANGLES x a few emotions, head-crop refs -> bench/<name>: per-angle face pass + labelled sheet.
    (The 20-shot benchmark is mostly front-on shots, so it cannot show whether side / back / high / low views work.)"""
    d = f"{B}/{name}"; os.makedirs(d, exist_ok=True); rf = load_faces(); rows, files, labels = [], [], []
    o, pl, li = "a white t-shirt and jeans", "on a city sidewalk", "overcast daylight"
    for a, (shot, fr) in enumerate(ANGLES):
        for j, emo in enumerate(emos.split(",")):
            w, h = bench.SIZE[fr]; dst = f"{d}/a{a:02d}_{j}.png"
            if not make(prompt(shot, emo, o, pl, li), f"infl/bench/{name}_{a}_{j}", dst, w, h, 7000 + a * 10 + j, rf): continue
            r = qc.check(dst); rows.append(dict(angle=a, shot=shot, emo=emo, id=r["id"], ok=r["ok"], reason=r["reason"]))
            files.append(dst); labels.append("a%02d %s %.2f" % (a, emo[:6], r["id"] or 0))
            print("  a%02d %-10s id %s %s" % (a, emo, r["id"], r["reason"]), flush=True)
    json.dump(rows, open(f"{d}/metrics.json", "w"), indent=1); sheet(files, f"{d}/sheet.jpg", cols=6, w=220, labels=labels)
    print("RESULT %s pass %d/%d" % (name, sum(r["ok"] for r in rows), len(rows)))

# ------------------------------------------------------------------ camera rotation (Qwen-Image-Edit 2511 + fal Multiple-Angles LoRA, Apache-2.0)
# Dec 11 angle test: Klein kept almost every shot a front-facing selfie (profile, behind, low/high angle ignored), so
# angles come from a camera-rotation model applied to a good Klein photo. LoRA prompt: "<sks> {azimuth} {elevation} {distance}".
ANGLE_LORA = "qwen-image-edit-2511-multiple-angles-lora.safetensors"
ROTS = [("front-left quarter view", "eye-level shot"), ("front-right quarter view", "eye-level shot"),
        ("left side view", "eye-level shot"), ("right side view", "eye-level shot"),
        ("back-left quarter view", "eye-level shot"), ("back view", "eye-level shot"),
        ("front view", "low-angle shot"), ("front view", "high-angle shot"),
        ("front-right quarter view", "low-angle shot"), ("front-left quarter view", "elevated shot")]

def wf_rotate(img, view, elev, dist, prefix, w, h, seed=None, strength=0.9):
    from inf import wf_edit
    wf = wf_edit(f"<sks> {view} {elev} {dist}", [img], prefix, w=w, h=h, seed=seed)
    wf["1"]["inputs"]["unet_name"] = "qwen_image_edit_2511_bf16.safetensors"
    wf["2"]["inputs"]["lora_name"] = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"; wf["9"]["inputs"]["steps"] = 4
    wf["2b"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": ANGLE_LORA, "strength_model": strength}}
    wf["3"]["inputs"]["model"] = ["2b", 0]
    return wf

def rotatetest(name="K_rot", srcs="a00_0,a07_0,a10_0"):
    """Rotate the camera around good front Klein photos (from bench/K_angles) and face-gate every result.
    Back views have no face to check: judged by eye on the sheet."""
    from PIL import Image
    d = f"{B}/{name}"; os.makedirs(d, exist_ok=True); rows, files, labels = [], [], []
    dist = {"a00": "close-up", "a07": "medium shot", "a10": "wide shot"}
    for s in srcs.split(","):
        src = f"{B}/K_angles/{s}.png"; nm = f"rot_src_{s}.png"; shutil.copy(src, f"{INP}/{nm}")
        w, h = Image.open(src).size; files.append(src); labels.append(f"{s} source")
        for j, (view, elev) in enumerate(ROTS):
            dst = f"{d}/{s}_r{j:02d}.png"
            shutil.copy(post(wf_rotate(nm, view, elev, dist.get(s[:3], "medium shot"), f"infl/rot/{s}_{j}", w, h, seed=500 + j))[0], dst)
            sf = qc.safety(dst)
            if not sf["ok"]: os.remove(dst); print("  SAFETY reject", dst); continue
            r = qc.check(dst); rows.append(dict(src=s, view=view, elev=elev, id=r["id"], ok=r["ok"], reason=r["reason"]))
            files.append(dst); labels.append("%s %s %s %s" % (s[:3], view.replace(" view", "")[:14], elev.split("-")[0][:5], "%.2f" % r["id"] if r["id"] else "noface"))
            print("  %s %-24s %-15s id %s %s" % (s, view, elev, r["id"], r["reason"]), flush=True)
    json.dump(rows, open(f"{d}/metrics.json", "w"), indent=1); sheet(files, f"{d}/sheet.jpg", cols=6, w=220, labels=labels)
    face = [r for r in rows if r["id"] is not None]
    print("RESULT %s face found %d/%d, pass %d/%d" % (name, len(face), len(rows), sum(r["ok"] for r in face), len(face)))

# ------------------------------------------------------------------ Mira Klein LoRA: pick checkpoint, compare with Z-Image v2
CK = "/workspace/aitk/output/mira_klein_v1"; LORAS = "/workspace/ComfyUI/models/loras"
PICK = [0, 3, 5, 7, 12, 15]          # benchmark shots: close / half / full mix

def lora_name(step):
    src = f"{CK}/mira_klein_v1_{int(step):09d}.safetensors"
    if not os.path.exists(src): src = f"{CK}/mira_klein_v1.safetensors"   # the last step is saved without a number
    nm = f"mira_klein_s{int(step)}.safetensors"
    if not os.path.exists(f"{LORAS}/{nm}"): shutil.copy(src, f"{LORAS}/{nm}")
    return nm

def lorapick(steps="1250,1500,1750,2000", strength=1.0):
    """Face-gate each checkpoint on 6 benchmark shots (Klein distilled + LoRA, no refs). Owner's eye decides ties."""
    res = {}; d = f"{B}/K_pick"; os.makedirs(d, exist_ok=True); files, labels = [], []
    for s in steps.split(","):
        nm = lora_name(s); ids = []
        for i in PICK:
            sh, emo, o, pl, li, fr = bench.SHOTS[i]; w, h = bench.SIZE[fr]; dst = f"{d}/s{s}_{i:02d}.png"
            pr = f"{m.TRIGGER}, " + prompt(sh, emo, o + bench.CLOTHED, pl, li).replace(ID + ". ", "")
            if not make(pr, f"infl/kpick/{s}_{i}", dst, w, h, 9000 + i, [], loras=[(nm, float(strength))]): continue
            r = qc.check(dst); ids.append(r["id"] or 0); files.append(dst); labels.append("s%s %02d %.2f" % (s, i, r["id"] or 0))
        res[s] = round(float(np.mean(ids)), 3); print("PICK", s, res[s], flush=True)
    sheet(files, f"{d}/sheet.jpg", cols=6, w=200, labels=labels)
    json.dump(res, open(f"{d}/scores.json", "w"), indent=1); print("BEST", max(res, key=res.get), res)

def compare(step, strength=1.0):
    """Side by side for the owner: real v2 photo | Z-Image v2 (A_base) | Klein+LoRA | Klein+LoRA+face refs, same shots."""
    nm = lora_name(step); rf = load_faces(); d = f"{B}/K_compare_s{step}"; os.makedirs(d, exist_ok=True)
    base = sorted(glob.glob(W + "/base/*.png")); files, labels = [], []
    for n, i in enumerate([0, 2, 3, 5, 7, 9, 12, 15]):
        sh, emo, o, pl, li, fr = bench.SHOTS[i]; w, h = bench.SIZE[fr]
        files += [base[n * 4], f"{B}/A_base/{i:02d}.png"]; labels += ["REAL v2", "Z-Image %02d" % i]
        for tag, refs_ in (("lora", []), ("lora+refs", rf)):
            dst = f"{d}/{tag}_{i:02d}.png"
            pr = (f"{m.TRIGGER}, " + prompt(sh, emo, o + bench.CLOTHED, pl, li).replace(ID + ". ", "")) if not refs_ else f"{m.TRIGGER}, " + prompt(sh, emo, o + bench.CLOTHED, pl, li)
            if make(pr, f"infl/kcmp/{tag}_{i}", dst, w, h, 9000 + i, refs_, loras=[(nm, float(strength))]):
                r = qc.check(dst); files.append(dst); labels.append("%s %.2f" % (tag, r["id"] or 0))
    sheet(files, f"{d}/sheet.jpg", cols=4, w=240, labels=labels); print("COMPARE", d + "/sheet.jpg")

# ------------------------------------------------------------------ angle pipeline: Klein makes Mira -> Qwen rotates camera -> Klein restores her face
def face_fix(path, pr, lora, rf, denoise=0.45):
    """Crop her face (with margin), redraw it with Klein + her LoRA + reference photos at low denoise, blend back.
    Same idea as the Z-Image face pass (mira3.face_detail) but with the Klein identity stack."""
    from PIL import Image, ImageFilter
    cv2 = qc._tools()["cv2"]; det = qc._T["det"]; img = cv2.imread(path); h, w = img.shape[:2]
    det.setInputSize((w, h)); _, f = det.detect(img)
    if f is None or len(f) == 0: return False
    x, y, fw, fh = [int(v) for v in max(f, key=lambda r: r[2] * r[3])[:4]]
    mg = int(max(fw, fh) * 0.9); x0, y0, x1, y1 = max(0, x - mg), max(0, y - mg), min(w, x + fw + mg), min(h, y + fh + mg)
    src = Image.open(path).convert("RGB"); crop = src.crop((x0, y0, x1, y1))
    bw = 1024; bh = int(bw * crop.height / crop.width) // 16 * 16
    nm = "kfix_" + os.path.basename(path); crop.resize((bw, bh), Image.LANCZOS).save(f"{INP}/{nm}")
    wf = klein_wf(f"{m.TRIGGER}, {ID}. {pr}, detailed face, sharp eyes, realistic skin texture with pores", "infl/kfix/f", rf, w=bw, h=bh,
                  seed=random.randint(1, 10**9), loras=[(lora, 1.0)])
    wf["20"] = {"class_type": "LoadImage", "inputs": {"image": nm}}
    wf["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["3", 0]}}
    wf["9"]["inputs"]["latent_image"] = ["21", 0]; wf["9"]["inputs"]["denoise"] = denoise; del wf["8"]
    new = Image.open(post(wf)[0]).convert("RGB").resize(crop.size, Image.LANCZOS)
    mk = Image.new("L", crop.size, 0); mm = int(min(crop.size) * 0.18)
    mk.paste(255, (mm, mm, crop.size[0] - mm, crop.size[1] - mm)); mk = mk.filter(ImageFilter.GaussianBlur(mm * 0.6))
    src.paste(new, (x0, y0), mk); src.save(path); return True

def anglepipe(step=3500, name="K_anglepipe"):
    """3 front Klein photos (close / half / full) x 10 camera rotations; every rotation gets Klein's face fix, then the gates.
    Sheet shows before -> after face scores per view so the owner can judge each angle."""
    from PIL import Image
    lora = lora_name(step); rf = load_faces(); d = f"{B}/{name}"; os.makedirs(d, exist_ok=True)
    o, pl, li = "a white t-shirt and jeans", "on a city sidewalk", "overcast daylight"
    srcs = [(ANGLES[0][0], "close", "close-up"), (ANGLES[9][0].replace("mirror selfie, her face fully visible next to the phone", "photo taken by a friend"), "half", "medium shot"),
            (ANGLES[10][0], "full", "wide shot")]
    rows, files, labels = [], [], []
    for n, (shot, fr, dist) in enumerate(srcs):
        w, h = bench.SIZE[fr]; pr = prompt(shot, "neutral", o, pl, li); src = f"{d}/src{n}.png"
        if not make(f"{m.TRIGGER}, {pr}", f"infl/kap/src{n}", src, w, h, 4200 + n, rf, loras=[(lora, 1.0)]): continue
        files.append(src); labels.append("src%d %.2f" % (n, qc.check(src)["id"] or 0))
        snm = f"kap_src{n}.png"; shutil.copy(src, f"{INP}/{snm}")
        for j, (view, elev) in enumerate(ROTS):
            dst = f"{d}/r{n}_{j:02d}.png"
            shutil.copy(post(wf_rotate(snm, view, elev, dist, f"infl/kap/r{n}_{j}", w, h, seed=600 + j))[0], dst)
            if not qc.safety(dst)["ok"]: os.remove(dst); continue
            before = qc.check(dst)["id"]
            if before is not None: face_fix(dst, f"{shot.split(',')[0]}, {view}, {elev}, wearing {o}, {pl}, {li}", lora, rf)
            r = qc.check(dst); rows.append(dict(src=n, view=view, elev=elev, before=before, id=r["id"], ok=r["ok"], reason=r["reason"]))
            files.append(dst); labels.append("%s %s %s>%s" % (view.replace(" view", "").replace("quarter", "3/4")[:12], elev[:4],
                                                             "%.2f" % before if before else "-", "%.2f" % r["id"] if r["id"] else "noface"))
            print("  src%d %-24s %-15s before %s after %s %s" % (n, view, elev, before, r["id"], r["reason"]), flush=True)
    json.dump(rows, open(f"{d}/metrics.json", "w"), indent=1); sheet(files, f"{d}/sheet.jpg", cols=6, w=220, labels=labels)
    face = [r for r in rows if r["id"] is not None]
    print("RESULT %s face found %d/%d, pass %d/%d" % (name, len(face), len(rows), sum(r["ok"] for r in face), len(face)))

def zanglepipe(name="Z_anglepipe"):
    """Fallback route: Z-Image v2 (owner-approved face AND body) makes the photo -> Qwen rotates the camera -> v2 face pass.
    Nothing is pasted between models; the rotated photo is the same image, so light and body stay consistent."""
    from PIL import Image
    d = f"{B}/{name}"; os.makedirs(d, exist_ok=True); V2 = [("mira_v2.safetensors", 1.0), (m.REAL, 0.4)]
    o, pl, li = "a white t-shirt and jeans", "on a city sidewalk", "overcast daylight"
    srcs = [("close-up candid photo taken by a friend, facing the camera", "close", "close-up"),
            ("half-body photo taken by a friend, facing the camera", "half", "medium shot"),
            ("full-length photo from 4 meters away, her whole body visible from head to feet, facing the camera", "full", "wide shot")]
    orig = m.wf_refine
    m.wf_refine = lambda n_, fp, prefix, loras, denoise=0.35, seed=None: orig(n_, fp, prefix, loras, denoise=0.5, seed=seed)
    rows, files, labels = [], [], []
    for n, (shot, fr, dist) in enumerate(srcs):
        w, h = bench.SIZE[fr]; pr = m.p_life(shot, "neutral", o + bench.CLOTHED, pl, li); src = f"{d}/src{n}.png"
        shutil.copy(post(m.wf_photo(pr, f"infl/zap/src{n}", V2, w=w, h=h, seed=4300 + n))[0], src)
        m.face_detail(src, pr, [("mira_v2.safetensors", 1.0)])
        files.append(src); labels.append("src%d %.2f" % (n, qc.check(src)["id"] or 0))
        snm = f"zap_src{n}.png"; shutil.copy(src, f"{INP}/{snm}")
        for j, (view, elev) in enumerate(ROTS):
            dst = f"{d}/r{n}_{j:02d}.png"
            shutil.copy(post(wf_rotate(snm, view, elev, dist, f"infl/zap/r{n}_{j}", w, h, seed=600 + j))[0], dst)
            if not qc.safety(dst)["ok"]: os.remove(dst); continue
            before = qc.check(dst)["id"]
            if before is not None: m.face_detail(dst, m.p_life(f"{view}, {elev}", "neutral", o, pl, li), [("mira_v2.safetensors", 1.0)])
            r = qc.check(dst); rows.append(dict(src=n, view=view, elev=elev, before=before, id=r["id"], ok=r["ok"], reason=r["reason"]))
            files.append(dst); labels.append("%s %s %s>%s" % (view.replace(" view", "").replace("quarter", "3/4")[:12], elev[:4],
                                                             "%.2f" % before if before else "-", "%.2f" % r["id"] if r["id"] else "noface"))
            print("  src%d %-24s %-15s before %s after %s %s" % (n, view, elev, before, r["id"], r["reason"]), flush=True)
    m.wf_refine = orig
    json.dump(rows, open(f"{d}/metrics.json", "w"), indent=1); sheet(files, f"{d}/sheet.jpg", cols=6, w=220, labels=labels)
    face = [r for r in rows if r["id"] is not None]
    print("RESULT %s face found %d/%d, pass %d/%d" % (name, len(face), len(rows), sum(r["ok"] for r in face), len(face)))

def emotest(step=3500, name="K_emotions"):
    """Every emotion x close-up and half-body, Klein + her LoRA + references: does her face hold through strong expressions?"""
    lora = lora_name(step); rf = load_faces(); d = f"{B}/{name}"; os.makedirs(d, exist_ok=True); rows, files, labels = [], [], []
    shots = [("close-up candid photo taken by a friend", "close", "a cream knit sweater", "in a busy coffee shop", "warm indoor light"),
             ("half-body photo taken by a friend", "half", "a denim jacket over a white tee", "in a park in autumn", "golden hour sun")]
    for e, emo in enumerate(EMOS):
        for j, (shot, fr, o, pl, li) in enumerate(shots):
            w, h = bench.SIZE[fr]; dst = f"{d}/e{e:02d}_{j}.png"
            if not make(f"{m.TRIGGER}, " + prompt(shot, emo, o, pl, li), f"infl/kemo/{e}_{j}", dst, w, h, 8100 + e * 10 + j, rf, loras=[(lora, 1.0)]): continue
            r = qc.check(dst); rows.append(dict(emo=emo, framing=fr, id=r["id"], ok=r["ok"], reason=r["reason"]))
            files.append(dst); labels.append("%s %s %.2f" % (emo[:10], fr, r["id"] or 0))
            print("  %-11s %-5s id %s %s" % (emo, fr, r["id"], r["reason"]), flush=True)
    json.dump(rows, open(f"{d}/metrics.json", "w"), indent=1); sheet(files, f"{d}/sheet.jpg", cols=6, w=220, labels=labels)
    print("RESULT %s pass %d/%d" % (name, sum(r["ok"] for r in rows), len(rows)))

def report():
    meta = json.load(open(DK + "/meta.json")); ks = sorted(meta)
    for a in range(len(ANGLES)):
        xs = [meta[k] for k in ks if meta[k]["angle"] == a]
        if xs: print("ANGLE %02d pass %d/%d  %s" % (a, sum(x["ok"] for x in xs), len(xs), ANGLES[a][0][:60]))
    for e in EMOS:
        xs = [meta[k] for k in ks if meta[k]["emo"] == e]
        if xs: print("EMO %-11s pass %d/%d" % (e, sum(x["ok"] for x in xs), len(xs)))
    ok = [k for k in ks if meta[k]["ok"]]; print("PASS %d/%d" % (len(ok), len(ks)))
    os.makedirs(DK + "/sheets", exist_ok=True)
    for g in range(0, len(ks), 30):     # review sheets: every candidate, pass/fail in the label
        part = ks[g:g + 30]
        sheet([f"{DK}/cand/{k}.png" for k in part], f"{DK}/sheets/cand_{g // 30 + 1}.jpg", cols=6, w=220,
              labels=["%s %s %s %.2f" % (k, "OK" if meta[k]["ok"] else "--", meta[k]["emo"][:7], meta[k]["id"] or 0) for k in part])

def select(drop=""):
    """Passing candidates (minus any the owner rejects: python klein.py select k003,k017) -> dataset_k/train with captions."""
    meta = json.load(open(DK + "/meta.json")); bad = set(x.strip() for x in drop.split(",") if x.strip())
    out = DK + "/train"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    keep = [k for k in sorted(meta) if meta[k]["ok"] and k not in bad]
    for k in keep:
        v = meta[k]; shutil.copy(f"{DK}/cand/{k}.png", f"{out}/{k}.png")
        open(f"{out}/{k}.txt", "w").write(f"{m.TRIGGER}, {v['shot']}, {m.EMOTIONS.get(v['emo'], v['emo'])}, wearing {v['outfit']}, {v['place']}, {v['light']}, candid phone photo")
    print("TRAIN", len(keep))

if __name__ == "__main__":
    {"refs": refs, "bench": run_bench, "angles": angletest, "rotate": rotatetest, "lorapick": lorapick, "compare": compare, "anglepipe": anglepipe, "zanglepipe": zanglepipe, "emotions": emotest, "dataset": dataset, "report": report, "select": select}[_args[0]](*_args[1:])
