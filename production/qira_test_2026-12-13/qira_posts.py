"""Qira Valen 5-post / 20-image production test. v4 step 2500 @1.0 + Realstagram 0.4, Z-Image Turbo 8 steps cfg 1, 1024x1280 (4:5).
No v2 LoRA, no v2 face correction. RAW = generation; REFINED = v4-LoRA face pass (mira3.face_detail with v4 s2500, denoise 0.5).
Our pipeline has no reference-image conditioning for Z-Image, so 'reference' is enforced by a fixed character descriptor + per-post outfit text,
and measured by SFace cosine against the chosen character reference (qira/reference/ref_9006.png).
Note: at cfg 1 the JSON negative prompt has no effect in Z-Image Turbo (recorded, not used)."""
import os, json, shutil, numpy as np
import mira3 as m, qc
from mira2 import post, sheet
O = m.W + "/qira"; R = O + "/reference/ref_9006.png"
for d in ("raw", "refined"): os.makedirs(f"{O}/{d}", exist_ok=True)
J = json.load(open(O + "/qira_posts.json"))
COMMON = J["settings"]["common_prompt"]
QIRA = "with a chin-length black bob with blunt bangs and light freckles"
L = [("mira_v4_s2500.safetensors", 1.0), (m.REAL, 0.4)]
orig = m.wf_refine
def refine(path, pr):
    m.wf_refine = lambda n_, f, prefix, loras, denoise=0.35, seed=None: orig(n_, f, prefix, loras, denoise=0.5, seed=seed)
    try: m.face_detail(path, pr, [("mira_v4_s2500.safetensors", 1.0)])
    finally: m.wf_refine = orig
qc._tools() if hasattr(qc, "_tools") else None
def emb(p):
    try:
        e, _ = qc._embed(p); e = np.asarray(e, np.float32).ravel(); return e / np.linalg.norm(e)
    except Exception: return None
REF = emb(R)
log = json.load(open(O + "/qira_log.json")) if os.path.exists(O + "/qira_log.json") else {}
for p in J["posts"]:
    for i, im in enumerate(p["images"]):
        k = im["id"]; seed = 9100 + p["post_id"] * 10 + i; raw, ref = f"{O}/raw/{k}.png", f"{O}/refined/{k}.png"
        char = im.get("character_required", True)
        pr = f"zmira, {im['prompt'].rstrip('.')}, {QIRA}. {COMMON}" if char else f"{im['prompt'].rstrip('.')}, natural window light, authentic iPhone photography, realistic textures."
        loras = L if char else [(m.REAL, 0.4)]
        if not os.path.exists(raw): shutil.copy(post(m.wf_photo(pr, f"qira/{k}", loras, w=1024, h=1280, seed=seed))[0], raw)
        if not os.path.exists(ref):
            shutil.copy(raw, ref)
            if char: refine(ref, pr)
        e0, e1 = (emb(raw), emb(ref)) if char else (None, None)
        c0 = round(float(e0 @ REF), 4) if e0 is not None else None; c1 = round(float(e1 @ REF), 4) if e1 is not None else None
        log[k] = dict(post=p["post_id"], title=p["title"], prompt=pr, seed=seed, loras=loras, steps=8, cfg=1, size=[1024, 1280],
                      character=char, refine="v4 s2500 face pass @0.5" if char else "none", raw_cos_ref=c0, refined_cos_ref=c1, safe=qc.safety(raw)["ok"])
        json.dump(log, open(O + "/qira_log.json", "w"), indent=1); print(k, c0, c1, log[k]["safe"], flush=True)
def lab(k, key): v = log[k][key]; return f"{k} {'' if v is None else v}"
for d, key in (("raw", "raw_cos_ref"), ("refined", "refined_cos_ref")):
    for p in J["posts"]:
        ids = [im["id"] for im in p["images"]]; sheet([f"{O}/{d}/{k}.png" for k in ids], f"{O}/carousel_P{p['post_id']}_{d}.jpg", cols=4, w=400, labels=[lab(k, key) for k in ids])
    ids = [im["id"] for p in J["posts"] for im in p["images"]]; sheet([f"{O}/{d}/{k}.png" for k in ids], f"{O}/contact_all20_{d}.jpg", cols=4, w=300, labels=[lab(k, key) for k in ids])
def st(key):
    v = [x[key] for x in log.values() if x[key] is not None]
    return dict(n_faces=len(v), mean=round(float(np.mean(v)), 4), min=round(float(np.min(v)), 4), same_person_ge_0363=round(float(np.mean([x >= 0.363 for x in v])), 3))
S = dict(reference="qira/reference/ref_9006.png", metric="SFace cosine vs reference (OpenCV same-person threshold 0.363)", raw=st("raw_cos_ref"), refined=st("refined_cos_ref"),
         per_post={pp: dict(raw=round(float(np.mean([x["raw_cos_ref"] for x in log.values() if x["post"] == pp and x["raw_cos_ref"] is not None])), 4),
                            refined=round(float(np.mean([x["refined_cos_ref"] for x in log.values() if x["post"] == pp and x["refined_cos_ref"] is not None])), 4)) for pp in range(1, 6)},
         no_face=[k for k, x in log.items() if x["character"] and x["raw_cos_ref"] is None], unsafe=[k for k, x in log.items() if not x["safe"]])
json.dump(S, open(O + "/qira_summary.json", "w"), indent=1); print("SUMMARY", json.dumps(S)); print("QIRA DONE")
