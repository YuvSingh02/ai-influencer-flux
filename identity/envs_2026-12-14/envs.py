"""Mira in 6 environments x 3 seeds with the best existing V2 workflow (identity recipe B + face pass).
No training, no new models: Z-Image Turbo + qwen_3_4b + ae + mira_v2 LoRA + Realstagram (all existing), YuNet/SFace gate.
  python envs.py setup   # download the existing models + approved refs
  python envs.py gen     # 18 images (raw + face pass)  -> /workspace/envs/{raw,final}/
  python envs.py score   # SFace vs approved refs, eye colour, skin texture, sharpness, face size -> scores.csv
  python envs.py sheets  # numbered sheets + per-image face crops
  python envs.py upload  # HF yuvraj1205/mira-flux-lora identity/envs_2026-12-14/
"""
import os, sys, json, time, random, shutil, csv, glob, subprocess, urllib.request, uuid
import numpy as np

CU = "/workspace/ComfyUI"; M = f"{CU}/models"; INP = f"{CU}/input"; OUTD = f"{CU}/output"; API = "http://127.0.0.1:18188"
O = "/workspace/envs"; ONNX = f"{M}/onnx/"; HERE = os.path.dirname(os.path.abspath(__file__)); REPO = "yuvraj1205/mira-flux-lora"

# ---- recipe B (ai-influencer-studio v3/v31_settings.json) ----
BODY_LORAS = [("mira_v2.safetensors", 1.0), ("REALSTAGRAM_ZIMG.safetensors", 0.4)]
FACE_LORAS = [("mira_v2.safetensors", 1.0)]; FACE_DENOISE = 0.5

# ---- prompt pieces (mira2.py TRIGGER/AGE/BODY_TRAIN/SIGN + identity anchors from C14/C24) ----
ID = ("zmira, a woman in her mid-20s with a normal healthy curvy build, clothing size medium, with her signature blunt straight bangs and freckles, "
      "East Asian features, a soft round face, dark brown eyes, shoulder-length straight black hair")
STYLE = ("candid smartphone photo taken by a friend, shot on an iPhone, everything in focus with a sharp detailed background, natural light, "
         "unedited, realistic skin texture with pores, real photo, fully clothed, no text, no watermark")
FRAMES = {"close": ("close-up portrait from the chest up", 1024, 1280),
          "medium": ("three-quarter length photo from the knees up", 1024, 1280),
          "full": ("full-length photo, her whole body visible from head to shoes", 896, 1536)}
ENVS = [
 ("E1_cafe", "in a luxury cafe with marble tables and large windows", "soft natural window light falling on her face", [
   ("close", "sitting at a marble table holding a cappuccino cup with both hands, soft smile", "a cream cable-knit sweater"),
   ("medium", "sitting by the window, one elbow on the table, looking at the camera, relaxed smile", "a fitted black turtleneck and a camel blazer"),
   ("full", "standing next to the cafe window, weight on one leg, arms relaxed", "a fitted light blue shirt tucked into high-waisted beige trousers and loafers")]),
 ("E2_nyc", "on a busy New York City street with yellow cabs, crosswalk and tall buildings", "bright overcast daylight", [
   ("close", "standing on the sidewalk, looking at the camera, slight smile, people blurred in the background", "a black leather jacket over a white t-shirt"),
   ("medium", "walking across the crosswalk toward the camera, holding a coffee cup", "a beige trench coat over a navy knit dress"),
   ("full", "walking on the sidewalk toward the camera, arms relaxed, natural stride", "a fitted grey sweater, straight-leg blue jeans and white sneakers")]),
 ("E3_beach", "on a sandy beach at sunset with the ocean behind her", "warm golden sunset backlight with soft fill light on her face", [
   ("close", "looking over her shoulder at the camera, wind in her hair, soft smile", "a white linen shirt"),
   ("medium", "standing at the water's edge, hands relaxed, happy smile", "a flowing light blue midi sundress with thin straps"),
   ("full", "walking barefoot on wet sand along the shoreline, arms relaxed", "a loose white linen shirt over a fitted beige tank top and rolled-up linen trousers")]),
 ("E4_hotel", "in a luxury hotel bedroom with a neatly made white bed, wooden headboard and floor-to-ceiling windows", "soft morning daylight from the windows", [
   ("close", "sitting on the edge of the made bed, looking at the camera, gentle smile", "a soft beige knit cardigan over a white top"),
   ("medium", "sitting in an armchair by the window holding a book, relaxed smile", "a fitted cream ribbed long-sleeve top and wide-leg trousers"),
   ("full", "standing by the floor-to-ceiling window, arms relaxed, looking at the camera", "a fitted sage green knit midi dress with long sleeves and white sneakers")]),
 ("E5_rooftop", "at a rooftop restaurant at night with the city skyline lights behind her", "warm string lights and candle light on her face, dark night sky", [
   ("close", "sitting at a table with a glass of sparkling water, candle light on her face, soft smile", "a black satin blouse"),
   ("medium", "standing by the rooftop railing, city lights behind her, looking at the camera", "a fitted burgundy long-sleeve midi dress"),
   ("full", "standing on the rooftop terrace, arms relaxed, city skyline behind her", "a fitted black long-sleeve top, black tailored trousers and heeled boots")]),
 ("E6_garden", "in a lush outdoor garden with flowers and green hedges", "bright midday sunlight with natural hard shadows", [
   ("close", "standing among flowers, squinting slightly in the sun, natural smile", "a white cotton blouse"),
   ("medium", "sitting on a wooden garden bench, hands in her lap, happy smile", "a yellow floral sundress with short sleeves"),
   ("full", "standing on a garden path, arms relaxed, looking at the camera", "a fitted white t-shirt tucked into high-waisted denim shorts and white sneakers")]),
]
SEEDS = {e[0]: [9101 + 10 * i + k for k in range(3)] for i, e in enumerate(ENVS)}

def prompt(env, frame, pose, outfit):
    place, light = env[1], env[2]
    return f"{ID}, {FRAMES[frame][0]}, {pose}, wearing {outfit}, {place}, {light}. {STYLE}"

def wf_photo(pr, prefix, loras, w, h, seed):
    wf = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
          "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2"}},
          "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
          "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": pr}},
          "7": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
          "8": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
          "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
          "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}}}
    m = ["1", 0]
    for i, (n, wt) in enumerate(loras):
        wf[f"L{i}"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": m, "lora_name": n, "strength_model": wt}}; m = [f"L{i}", 0]
    wf["5"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": m, "shift": 3.0}}
    wf["9"] = {"class_type": "KSampler", "inputs": {"model": ["5", 0], "seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "res_multistep",
               "scheduler": "simple", "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["8", 0], "denoise": 1.0}}
    return wf

def post(wf):
    cid = str(uuid.uuid4()); body = json.dumps({"prompt": wf, "client_id": cid}).encode()
    pid = json.loads(urllib.request.urlopen(urllib.request.Request(f"{API}/prompt", body, {"Content-Type": "application/json"})).read())["prompt_id"]
    while True:
        h = json.loads(urllib.request.urlopen(f"{API}/history/{pid}").read())
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error": raise RuntimeError(json.dumps(st)[:800])
            outs = [f"{OUTD}/{i.get('subfolder', '')}/{i['filename']}" for o in h[pid]["outputs"].values() for i in o.get("images", [])]
            if outs: return outs
        time.sleep(1)

def setup():
    Z = "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files"
    files = [("diffusion_models", f"{Z}/diffusion_models/z_image_turbo_bf16.safetensors"), ("text_encoders", f"{Z}/text_encoders/qwen_3_4b.safetensors"),
             ("vae", f"{Z}/vae/ae.safetensors"), ("loras", "https://huggingface.co/diobrando0/realstagram-zimg/resolve/main/REALSTAGRAM_ZIMG.safetensors")]
    G = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
    files += [("onnx", f"{G}/face_detection_yunet/face_detection_yunet_2023mar.onnx"), ("onnx", f"{G}/face_recognition_sface/face_recognition_sface_2021dec.onnx")]
    ps = []
    for d, u in files:
        os.makedirs(f"{M}/{d}", exist_ok=True); f = f"{M}/{d}/{os.path.basename(u)}"
        if not os.path.exists(f) or os.path.getsize(f) < 1000: ps.append(subprocess.Popen(["wget", "-q", "-c", "-O", f, u]))
    subprocess.run(["pip", "install", "-q", "opencv-python-headless"], check=False)
    from huggingface_hub import hf_hub_download
    shutil.copy(hf_hub_download("yuvraj1205/mira-lora", "v2/mira_v2.safetensors"), f"{M}/loras/mira_v2.safetensors")
    os.makedirs(f"{O}/refs", exist_ok=True)
    for f in ["C24__V2_121", "C02__V2_007", "C14__V2_073", "C01__V2_001", "C03__V2_011", "C18__V2_095"]:
        shutil.copy(hf_hub_download(REPO, f"identity/refs_approved_2026-12-14/images/{f}.png"), f"{O}/refs/{f[:3]}.png")
    for p in ps: p.wait()
    for d, u in files: f = f"{M}/{d}/{os.path.basename(u)}"; print(f, os.path.getsize(f))

def face_box(img):
    import cv2
    det = cv2.FaceDetectorYN.create(ONNX + "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.6)
    det.setInputSize((img.shape[1], img.shape[0])); _, f = det.detect(img)
    return None if f is None else max(f, key=lambda r: r[2] * r[3])

def face_pass(path, pr, out, seed):
    """recipe B face pass: crop face with 0.9x margin, redraw at 1024 px wide with mira_v2 1.0 at denoise 0.5, feathered blend."""
    import cv2
    from PIL import Image, ImageFilter
    img = cv2.imread(path); h, w = img.shape[:2]; f = face_box(img)
    if f is None: shutil.copy(path, out); return "no face"
    x, y, fw, fh = [int(v) for v in f[:4]]
    if fw > 0.35 * w: shutil.copy(path, out); return "face already large"
    m = int(max(fw, fh) * 0.9); x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(w, x + fw + m), min(h, y + fh + m)
    src = Image.open(path).convert("RGB"); crop = src.crop((x0, y0, x1, y1))
    big = crop.resize((1024, int(1024 * crop.height / crop.width) // 16 * 16), Image.LANCZOS); name = f"fd_{os.path.basename(path)}"; big.save(f"{INP}/{name}")
    wf = wf_photo(pr + ", detailed face, sharp eyes, realistic skin texture", "envs/fd", FACE_LORAS, 1024, 1024, seed)
    wf["20"] = {"class_type": "LoadImage", "inputs": {"image": name}}; wf["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["3", 0]}}
    wf["9"]["inputs"]["latent_image"] = ["21", 0]; wf["9"]["inputs"]["denoise"] = FACE_DENOISE; del wf["8"]
    new = Image.open(post(wf)[0]).convert("RGB").resize(crop.size, Image.LANCZOS)
    mask = Image.new("L", crop.size, 0); mm = int(min(crop.size) * 0.18)
    mask.paste(255, (mm, mm, crop.size[0] - mm, crop.size[1] - mm)); mask = mask.filter(ImageFilter.GaussianBlur(mm * 0.6))
    src.paste(new, (x0, y0), mask); src.save(out); return "face pass"

def gen():
    os.makedirs(f"{O}/raw", exist_ok=True); os.makedirs(f"{O}/final", exist_ok=True); cfg = []
    for env in ENVS:
        for k, (frame, pose, outfit) in enumerate(env[3]):
            sid = f"{env[0]}_{k + 1}"; seed = SEEDS[env[0]][k]; pr = prompt(env, frame, pose, outfit); _, w, h = FRAMES[frame]
            t = time.time(); out = post(wf_photo(pr, f"envs/{sid}", BODY_LORAS, w, h, seed))[0]; raw = f"{O}/raw/{sid}.png"; shutil.copy(out, raw)
            how = face_pass(raw, pr, f"{O}/final/{sid}.png", seed + 500)
            cfg.append(dict(id=sid, env=env[0], frame=frame, w=w, h=h, seed=seed, face_seed=seed + 500, prompt=pr, face_step=how, secs=round(time.time() - t, 1)))
            json.dump(cfg, open(f"{O}/config.json", "w"), indent=1); print(sid, how, cfg[-1]["secs"], "s", flush=True)
    json.dump(dict(workflow="identity recipe B + face pass (ai-influencer-studio v3/v31_settings.json)", body_loras=BODY_LORAS, face_loras=FACE_LORAS,
                   face_denoise=FACE_DENOISE, sampler=dict(steps=8, cfg=1.0, sampler="res_multistep", scheduler="simple", shift=3.0),
                   models=dict(unet="z_image_turbo_bf16.safetensors", clip="qwen_3_4b.safetensors (lumina2)", vae="ae.safetensors"),
                   example_workflow_api=wf_photo(prompt(ENVS[0], *ENVS[0][3][0][:1], *ENVS[0][3][0][1:]), "envs/E1_cafe_1", BODY_LORAS, 1024, 1280, SEEDS["E1_cafe"][0]),
                   images=cfg), open(f"{O}/config.json", "w"), indent=1)

def score():
    import cv2
    rec = cv2.FaceRecognizerSF.create(ONNX + "face_recognition_sface_2021dec.onnx", "")
    def emb(img, f): return rec.feature(rec.alignCrop(img, f))
    def iris(img, f):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float); ed = float(np.linalg.norm(f[6:8] - f[4:6])); rr = max(2, int(0.16 * ed)); px = []
        for (x, y) in (f[4:6], f[6:8]):
            x, y = int(x), int(y); c = lab[max(0, y - rr):y + rr + 1, max(0, x - rr):x + rr + 1].reshape(-1, 3)
            if len(c): px.append(c[c[:, 0] <= np.percentile(c[:, 0], 50)])
        L, a, b = np.median(np.concatenate(px), 0); return np.array([L * 100 / 255, a - 128, b - 128])
    def skin_hf(img, f):
        x, y, w, h = [int(v) for v in f[:4]]; g = cv2.resize(img[max(0, y):y + h, max(0, x):x + w], (256, 256)); s = 256 / w; vals = []
        for e, mc in ((f[4:6], f[10:12]), (f[6:8], f[12:14])):
            cx, cy = int(((e[0] + mc[0]) / 2 - x) * s), int(((e[1] + mc[1]) / 2 - y) * s); p = g[max(0, cy - 14):cy + 14, max(0, cx - 14):cx + 14]
            if p.shape[0] > 9 and p.shape[1] > 9:
                l = cv2.cvtColor(p, cv2.COLOR_BGR2LAB)[:, :, 0].astype(float); vals.append(float(np.std(l - cv2.GaussianBlur(l, (0, 0), 2))))
        return float(np.mean(vals)) if vals else None
    R = {}; eyes = []; hfs = []
    for c in ["C24", "C02", "C14", "C01", "C03"]:
        img = cv2.imread(f"{O}/refs/{c}.png"); f = face_box(img); R[c] = emb(img, f); eyes.append(iris(img, f)); hfs.append(skin_hf(img, f))
    eye_ref = np.median(eyes, 0); hf_ref = float(np.median(hfs))
    cfg = {c["id"]: c for c in json.load(open(f"{O}/config.json"))["images"]}; rows = []
    for sid in cfg:
        for stage in ("raw", "final"):
            img = cv2.imread(f"{O}/{stage}/{sid}.png"); f = face_box(img); r = dict(id=sid, stage=stage, env=cfg[sid]["env"], frame=cfg[sid]["frame"])
            if f is not None:
                e = emb(img, f); s = {c: float(rec.match(e, R[c], cv2.FaceRecognizerSF_FR_COSINE)) for c in R}
                ed = float(np.linalg.norm(f[6:8] - f[4:6])) + 1e-6
                r.update(sf_C14=round(s["C14"], 3), sf_C24=round(s["C24"], 3), sf_mean5=round(float(np.mean(list(s.values()))), 3), sf_min5=round(min(s.values()), 3),
                         face_px=int(f[2]), yaw=round(abs(f[8] - (f[4] + f[6]) / 2) / ed, 3))
                ir = iris(img, f); r.update(eye_L=round(float(ir[0]), 1), eye_dE=round(float(np.linalg.norm(ir - eye_ref)), 1))
                hf = skin_hf(img, f); r["skin_hf"] = round(hf, 2) if hf else ""; r["skin_hf_vs_refs"] = round(hf / hf_ref, 2) if hf else ""
                x, y, w, h = [int(v) for v in f[:4]]; g = cv2.cvtColor(cv2.resize(img[max(0, y):y + h, max(0, x):x + w], (256, 256)), cv2.COLOR_BGR2GRAY)
                r["sharp_face"] = round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); r["clip_hi_%"] = round(float((gray >= 250).mean() * 100), 2); r["clip_lo_%"] = round(float((gray <= 5).mean() * 100), 2)
            rows.append(r)
    keys = ["id", "stage", "env", "frame", "sf_C14", "sf_C24", "sf_mean5", "sf_min5", "face_px", "yaw", "eye_L", "eye_dE", "skin_hf", "skin_hf_vs_refs", "sharp_face", "clip_hi_%", "clip_lo_%"]
    with open(f"{O}/scores.csv", "w", newline="") as fh: w = csv.DictWriter(fh, keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    json.dump(dict(eye_ref_Lab=eye_ref.round(1).tolist(), skin_hf_ref=round(hf_ref, 2)), open(f"{O}/ref_stats.json", "w"))
    for r in rows:
        if r["stage"] == "final": print(r)

def sheets():
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    F = lambda s, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), s)
    sc = {(r["id"], r["stage"]): r for r in csv.DictReader(open(f"{O}/scores.csv"))}; cfg = json.load(open(f"{O}/config.json"))["images"]
    os.makedirs(f"{O}/sheets", exist_ok=True); os.makedirs(f"{O}/faces", exist_ok=True)
    C, W, H = 3, 600, 860; sh = None
    for i in range(0, 18, 6):   # 2 environments per sheet
        part = cfg[i:i + 6]; sh = Image.new("RGB", (C * W, 2 * (H + 60) + 50), "black"); d = ImageDraw.Draw(sh)
        d.text((10, 12), "Mira V2 environments (recipe B + face pass) - final images", fill="white", font=F(26, True))
        for k, c in enumerate(part):
            im = Image.open(f"{O}/final/{c['id']}.png").convert("RGB"); im.thumbnail((W, H)); x, y = (k % C) * W, 50 + (k // C) * (H + 60)
            sh.paste(im, (x + (W - im.width) // 2, y)); r = sc[(c["id"], "final")]
            d.text((x + 6, y + 6), c["id"], fill="yellow", font=F(26, True), stroke_width=3, stroke_fill="black")
            d.text((x + 6, y + H + 4), f"C14 {r['sf_C14'] or '-'}  C24 {r['sf_C24'] or '-'}  mean5 {r['sf_mean5'] or '-'}  eyeL {r['eye_L'] or '-'}", fill="yellow", font=F(17))
            d.text((x + 6, y + H + 28), f"{c['frame']}  face {r['face_px'] or '-'}px  skin {r['skin_hf_vs_refs'] or '-'}x refs  {c['face_step']}", fill="yellow", font=F(17))
        sh.save(f"{O}/sheets/envs_{i // 6 + 1}.jpg", quality=88)
    det_crops = []
    for c in cfg:
        for stage in ("raw", "final"):
            img = cv2.imread(f"{O}/{stage}/{c['id']}.png"); f = face_box(img)
            if f is None: continue
            x, y, w, h = [int(v) for v in f[:4]]; m = int(0.5 * max(w, h))
            cr = Image.fromarray(cv2.cvtColor(img[max(0, y - m):y + h + m, max(0, x - m):x + w + m], cv2.COLOR_BGR2RGB)).resize((384, 384), Image.LANCZOS)
            cr.save(f"{O}/faces/{c['id']}_{stage}.jpg", quality=90)
    refs = [Image.open(f"{O}/refs/{c}.png") for c in ("C14", "C24")]; fr = []
    for r_ in refs:
        img = cv2.cvtColor(np.array(r_.convert("RGB")), cv2.COLOR_RGB2BGR); f = face_box(img); x, y, w, h = [int(v) for v in f[:4]]; m = int(0.5 * max(w, h))
        fr.append(Image.fromarray(cv2.cvtColor(img[max(0, y - m):y + h + m, max(0, x - m):x + w + m], cv2.COLOR_BGR2RGB)).resize((384, 384)))
    tiles = [("C14 ref", fr[0]), ("C24 ref", fr[1])] + [(f"{c['id']}", Image.open(f"{O}/faces/{c['id']}_final.jpg")) for c in cfg if os.path.exists(f"{O}/faces/{c['id']}_final.jpg")]
    C = 5; S = 384; R_ = (len(tiles) + C - 1) // C; sh = Image.new("RGB", (C * S, R_ * (S + 30) + 50), "black"); d = ImageDraw.Draw(sh)
    d.text((10, 12), "Face crops (final) vs approved refs C14 / C24", fill="white", font=F(24, True))
    for k, (lab, t) in enumerate(tiles):
        x, y = (k % C) * S, 50 + (k // C) * (S + 30); sh.paste(t, (x, y)); d.text((x + 6, y + S + 4), lab, fill="yellow", font=F(18, True))
    sh.save(f"{O}/sheets/faces_vs_refs.jpg", quality=90)
    print("sheets done")

def upload():
    from huggingface_hub import HfApi
    for f in ["review.json", "REPORT.md"]:
        if os.path.exists(f"{HERE}/{f}"): shutil.copy(f"{HERE}/{f}", f"{O}/{f}")
    HfApi().upload_folder(folder_path=O, repo_id=REPO, path_in_repo="identity/envs_2026-12-14", ignore_patterns=["refs/*"],
                          commit_message="Mira V2 environments test (18 images, recipe B)")
    print("uploaded")

if __name__ == "__main__":
    {"setup": setup, "gen": gen, "score": score, "sheets": sheets, "upload": upload}[sys.argv[1]]()
