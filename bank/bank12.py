"""12-image validation test for a character reference bank (design: docs/superpowers/specs/2026-12-12-reference-bank-design.md).

Masters: existing Z-Image + v2 LoRA recipe (ai-influencer-studio, A_base: v2 1.0 + realism 0.4, face pass).
Angles:  official ComfyUI template `template_qwen_multiangle.app` graph (CameraAngle -> Qwen-Image-Edit 2511 + multiple-angles
         LoRA, shift 3.1, CFGNorm, index_timestep_zero, Lightning 4 steps / cfg 1) - same nodes and values, written in API form.
Emotions: official template `image_qwen_image_edit_2511` graph, full-quality branch (40 steps, cfg 4, no Lightning).
Every angle / emotion is made from a master. 2 seeds per shot. Checks: studio qc.check (face >= 0.45) + qc.safety.

Run on the GPU box from /workspace/influencer (studio scripts there):
  python bank12.py run        # 12 shots x 2 seeds -> bank/validation/
  python bank12.py sheet      # review sheet + run.json
  python bank12.py upload     # private HF yuvraj1205/mira-flux-lora/bank/mira/validation/
"""
import sys, os, json, glob, shutil, urllib.request
_args = sys.argv[1:]; sys.argv = sys.argv[:1]
import mira3 as m, qc
from mira2 import post, sheet
from inf import API

OUT = m.W + "/bank/validation"; os.makedirs(OUT, exist_ok=True)
QWEN = dict(unet="qwen_image_edit_2511_bf16.safetensors", clip="qwen_2.5_vl_7b_fp8_scaled.safetensors", vae="qwen_image_vae.safetensors",
            lightning="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", angles="qwen-image-edit-2511-multiple-angles-lora.safetensors")
MASTER_LORAS = [("mira_v2.safetensors", 1.0), (m.REAL, 0.4)]          # the owner-approved v2 look (bench A_base)
WHITE = ("plain seamless white studio background, soft even studio light, photorealistic skin texture with pores and fine "
         "flyaway hairs, natural expression, sharp focus, fully clothed, no text, no watermark")
OUTFIT = "a fitted white t-shirt, blue jeans and white sneakers"
EMO = {   # one edit instruction per emotion (design section 5, stage 3)
    "happy": "a big genuine happy smile showing her teeth, cheeks raised, eyes crinkled",
    "angry": "an angry expression: furrowed lowered brows, narrowed eyes, tense pressed lips",
    "sad": "a sad expression: inner brows raised, eyes looking down, corners of the mouth turned down",
    "surprised": "a surprised expression: raised eyebrows, wide open eyes, mouth open",
}
# id: (kind, source, pose/shot text or angle/emotion, framing)
SHOTS = {
    1: ("master", None, "full-length photo facing the camera, standing straight, arms relaxed, her whole body visible from head to feet", "full"),
    2: ("master", None, "full-length photo facing the camera, sitting on a white stool, her whole body visible from head to feet", "full"),
    3: ("master", None, "close-up portrait facing the camera, head and shoulders", "close"),
    4: ("angle", 1, (45, 0, 1.0), "full"), 5: ("angle", 1, (90, 0, 1.0), "full"), 6: ("angle", 1, (180, 0, 1.0), "full"),
    7: ("angle", 1, (0, -30, 1.0), "full"), 8: ("angle", 1, (0, 60, 1.0), "full"),
    9: ("emotion", 3, "happy", "close"), 10: ("emotion", 3, "angry", "close"), 11: ("emotion", 3, "sad", "close"), 12: ("emotion", 3, "surprised", "close"),
}
SEEDS = {i: (1000 + 10 * i, 1001 + 10 * i) for i in SHOTS}
SIZE = {"full": (896, 1344), "close": (1024, 1280)}
FACE_CHECKED = {1, 2, 3, 4, 7, 8, 9, 10, 11, 12}

# ------------------------------------------------------------------ body consistency (design section 6: per-view ratios)
VIEW_RATIOS = {1: ("shoulder_hip", "leg_torso", "shoulder_height"), 2: ("shoulder_hip",), 4: ("leg_torso",), 5: ("leg_torso",),
               6: ("shoulder_hip",), 7: (), 8: ()}          # 7, 8: owner's eye, flagged beyond +-25%
_R = {}
def _ratios(path):
    import cv2, numpy as np
    if "rtm" not in _R:
        from rtmlib import Wholebody
        _R["rtm"] = Wholebody(mode="balanced", backend="onnxruntime", device="cuda")
    kp, sc = _R["rtm"](cv2.imread(path))
    if len(kp) == 0: return {}
    i = int(np.argmax([s[:17].mean() for s in sc])); k, s = kp[i][:17], sc[i][:17]
    ok = lambda *j: all(s[x] > 0.5 for x in j)
    d = lambda a, b: float(np.linalg.norm(a - b)); r = {}
    if ok(5, 6, 11, 12): r["shoulder_hip"] = d(k[5], k[6]) / max(d(k[11], k[12]), 1e-6)
    if ok(5, 6, 11, 12, 15, 16):
        torso = d((k[5] + k[6]) / 2, (k[11] + k[12]) / 2)
        r["leg_torso"] = (d(k[11], k[15]) + d(k[12], k[16])) / 2 / max(torso, 1e-6)
    if ok(0, 5, 6, 15, 16): r["shoulder_height"] = d(k[5], k[6]) / max(d(k[0], (k[15] + k[16]) / 2), 1e-6)
    return r

def body_ref():
    """Median ratios over the approved v2 photos where the whole body is visible."""
    import numpy as np
    if "ref" not in _R:
        rs = [x for x in (_ratios(p) for p in sorted(glob.glob(m.W + "/base/*.png"))) if "leg_torso" in x]
        _R["ref"] = {k: float(np.median([x[k] for x in rs if k in x])) for k in ("shoulder_hip", "leg_torso", "shoulder_height")}
        _R["ref_n"] = len(rs)
    return _R["ref"]

def body_score(i, path):
    if i not in VIEW_RATIOS: return None
    r, ref = _ratios(path), body_ref()
    dev = {k: round(r[k] / ref[k] - 1, 3) for k in ("shoulder_hip", "leg_torso", "shoulder_height") if k in r and ref.get(k)}
    need = VIEW_RATIOS[i]
    ok = all(k in dev and abs(dev[k]) <= 0.10 for k in need) if need else None
    flag = any(abs(v) > 0.25 for v in dev.values())
    return dict(dev=dev, ok=ok, flag=flag, missing=[k for k in need if k not in dev])

def master_prompt(shot):
    # no body words: the v2 LoRA alone defines her body (Dec 11: body words changed her figure)
    return f"{m.TRIGGER}, {m.AGE}, {m.SIGN}, {shot}, a relaxed neutral expression, wearing {OUTFIT}, {WHITE}"

def wf_qwen(image, prompt_node, seed, angle_lora):
    """The official template subgraph in API form (same nodes, same values)."""
    wf = {"1": {"class_type": "LoadImage", "inputs": {"image": image}},
          "160": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["1", 0]}},
          "161": {"class_type": "UNETLoader", "inputs": {"unet_name": QWEN["unet"], "weight_dtype": "default"}},
          "162": {"class_type": "CLIPLoader", "inputs": {"clip_name": QWEN["clip"], "type": "qwen_image", "device": "default"}},
          "146": {"class_type": "VAELoader", "inputs": {"vae_name": QWEN["vae"]}},
          "151": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["162", 0], "vae": ["146", 0], "image1": ["160", 0], "prompt": prompt_node}},
          "149": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["162", 0], "vae": ["146", 0], "image1": ["160", 0], "prompt": ""}},
          "148": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["151", 0], "reference_latents_method": "index_timestep_zero"}},
          "147": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["149", 0], "reference_latents_method": "index_timestep_zero"}},
          "156": {"class_type": "VAEEncode", "inputs": {"pixels": ["160", 0], "vae": ["146", 0]}},
          "158": {"class_type": "VAEDecode", "inputs": {"samples": ["169", 0], "vae": ["146", 0]}},
          "9": {"class_type": "SaveImage", "inputs": {"images": ["158", 0], "filename_prefix": "bank/q"}}}
    mo = ["161", 0]
    if angle_lora:
        wf["220"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": mo, "lora_name": QWEN["angles"], "strength_model": 1.0}}; mo = ["220", 0]
    wf["145"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": mo, "shift": 3.1}}
    wf["152"] = {"class_type": "CFGNorm", "inputs": {"model": ["145", 0], "strength": 1.0}}
    if angle_lora:   # template default for multi-angle: 4-step Lightning on -> 4 steps, cfg 1
        wf["153"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["152", 0], "lora_name": QWEN["lightning"], "strength_model": 1.0}}
        model, steps, cfg = ["153", 0], 4, 1.0
    else:            # edit template full-quality branch: 40 steps, cfg 4
        model, steps, cfg = ["152", 0], 40, 4.0
    wf["169"] = {"class_type": "KSampler", "inputs": {"model": model, "positive": ["148", 0], "negative": ["147", 0], "latent_image": ["156", 0],
                                                      "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    return wf

def make(i, seed, best):
    kind, src, arg, fr = SHOTS[i]; dst = f"{OUT}/{i:02d}_s{seed}.png"
    if os.path.exists(dst): return dst, None
    if kind == "master":
        w, h = SIZE[fr]; pr = master_prompt(arg)
        shutil.copy(post(m.wf_photo(pr, f"bank/m{i}", MASTER_LORAS, w=w, h=h, seed=seed))[0], dst)
        orig = m.wf_refine   # face pass exactly as the approved A_base recipe (denoise 0.5)
        m.wf_refine = lambda n_, fp, prefix, loras, denoise=0.35, seed=None: orig(n_, fp, prefix, loras, denoise=0.5, seed=seed)
        try: m.face_detail(dst, pr, [("mira_v2.safetensors", 1.0)])
        finally: m.wf_refine = orig
    else:
        nm = f"bank_master_{src:02d}.png"; shutil.copy(best[src], f"{m.INP}/{nm}")
        if kind == "angle":
            ha, va, zoom = arg; pr = ["CA", 1]
            wf = wf_qwen(nm, pr, seed, True)
            wf["CA"] = {"class_type": "CameraAngle", "inputs": {"horizontal_angle": ha, "vertical_angle": va, "zoom": zoom}}
        else:
            pr = (f"Change only her facial expression to {EMO[arg]}. Keep her face, identity, hair, body, clothes and the white "
                  f"background exactly the same. Photorealistic.")
            wf = wf_qwen(nm, pr, seed, False)
        shutil.copy(post(wf)[0], dst)
    return dst, pr

def run():
    log_p = f"{OUT}/run.json"; log = json.load(open(log_p)) if os.path.exists(log_p) else {"shots": {}}
    log["comfyui"] = json.load(urllib.request.urlopen(API + "/system_stats")).get("system", {})
    log["models"] = dict(QWEN, master_loras=MASTER_LORAS, zimage="z_image_turbo_bf16.safetensors")
    best = {}
    for i in sorted(SHOTS):
        res = []
        for seed in SEEDS[i]:
            dst, pr = make(i, seed, best)
            sf = qc.safety(dst); r = qc.check(dst); b = body_score(i, dst)
            rec = dict(seed=seed, file=os.path.basename(dst), prompt=pr if isinstance(pr, str) else str(SHOTS[i][2]),
                       face=r["id"], face_ok=r["ok"] if i in FACE_CHECKED else None, reason=r["reason"], safe=sf["ok"], body=b)
            res.append(rec); print(i, seed, r["id"], r["reason"], "safe" if sf["ok"] else "UNSAFE", b, flush=True)
        ok = [x for x in res if x["safe"]] or res
        pick = max(ok, key=lambda x: x["face"] or -1)
        best[i] = f"{OUT}/{pick['file']}"
        log["shots"][str(i)] = dict(kind=SHOTS[i][0], source=SHOTS[i][1], arg=str(SHOTS[i][2]), seeds=res, best=pick["file"])
        json.dump(log, open(log_p, "w"), indent=1)
    face = [log["shots"][str(i)] for i in FACE_CHECKED]
    n = sum(1 for s in face if next(x for x in s["seeds"] if x["file"] == s["best"])["face_ok"])
    log["face_pass"] = f"{n}/10 (rule: >= 8/10)"
    bo = {i: next(x for x in log["shots"][str(i)]["seeds"] if x["file"] == log["shots"][str(i)]["best"])["body"] for i in VIEW_RATIOS}
    log["body"] = {str(i): (v or {}).get("ok") for i, v in bo.items()}; log["body_ref"] = dict(_R.get("ref", {}), n_photos=_R.get("ref_n"))
    print("BODY", log["body"]); json.dump(log, open(log_p, "w"), indent=1); print("FACE PASS", log["face_pass"])

def make_sheet():
    log = json.load(open(f"{OUT}/run.json")); files, labels = [], []
    for i in sorted(SHOTS):
        s = log["shots"][str(i)]
        for x in s["seeds"]:
            files.append(f"{OUT}/{x['file']}")
            b = x.get("body") or {}
            bt = "" if not b else (" body OK" if b.get("ok") else " body --" if b.get("ok") is False else " body eye") + ("!" if b.get("flag") else "")
            labels.append("#%d %s s%s face %s%s%s" % (i, s["arg"][:10], x["seed"], "%.2f" % x["face"] if x["face"] else "-", bt, " *" if x["file"] == s["best"] else ""))
    sheet(files, f"{OUT}/sheet.jpg", cols=6, w=260, labels=labels); print("SHEET", f"{OUT}/sheet.jpg")

def upload():
    from huggingface_hub import HfApi
    HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path=OUT, path_in_repo="bank/mira/validation", repo_id="yuvraj1205/mira-flux-lora")
    print("UPLOADED")

if __name__ == "__main__":
    {"run": run, "sheet": make_sheet, "upload": upload}[_args[0]]()
