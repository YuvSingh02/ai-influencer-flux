"""Mira V2/V4 hybrid pipeline: controlled experiment (separate from production; reads LoRAs, never changes them).

Phases (run on the GPU instance from /workspace/influencer, which holds mira2/mira3/qc):
  python hybrid.py gen                 # Phase 1: 18 raw V4 s2500 images (experiment.json prompts + seeds), timed
  # Phase 2: human/eye gate -> write routing.json  {id: {"route": "accept|facefix|img2img|regen", "reasons": [...]}}
  python hybrid.py sweep ID [ID ...]   # Phase 3a: V2 img2img at denoise 0.35/0.50/0.65/0.80 on a small subset
  python hybrid.py route DENOISE       # Phase 3b: apply routing (facefix = V2 face pass 0.5; img2img = V2 at DENOISE;
                                       #           regen = V4, new seed, max 2 retries) -> refined/, timed
  # re-gate every refined image by eye -> final.json {id: {"status": "accepted|rejected", "via": "...", "reasons": [...]}}
  python hybrid.py report              # sheets (before/after), SFace v2-anchor table, timing/cost
Nothing here edits datasets, LoRA files or the production scripts.
"""
import sys, os, json, time, shutil
import numpy as np
import mira3 as m, qc
from mira2 import post, sheet

H = os.path.dirname(os.path.abspath(__file__)); O = m.W + "/hybrid"
E = json.load(open(H + "/experiment.json")); S = E["settings"]
V4 = [("mira_v4_s2500.safetensors", 1.0), (m.REAL, 0.4)]
V2 = [("mira_v2.safetensors", 1.0), (m.REAL, 0.4)]
W, HH = S["width"], S["height"]; GPU_USD_H = float(os.environ.get("GPU_USD_H", "0.35"))
for d in ("raw", "sweep", "refined", "regen"): os.makedirs(f"{O}/{d}", exist_ok=True)
LOG = O + "/log.json"; log = json.load(open(LOG)) if os.path.exists(LOG) else {}
def save(): json.dump(log, open(LOG, "w"), indent=1)
def prompt(im): return f"{im['prompt'].rstrip('.')}. {S['common_prompt']}"
IM = {im["id"]: im for im in E["images"]}
orig = m.wf_refine

def v2_facefix(path, pr):
    m.wf_refine = lambda n_, f, prefix, loras, denoise=0.35, seed=None: orig(n_, f, prefix, loras, denoise=0.5, seed=seed)
    try: m.face_detail(path, pr, [("mira_v2.safetensors", 1.0)])
    finally: m.wf_refine = orig

def v2_img2img(src, dst, pr, dn, seed):
    name = "hy_" + os.path.basename(dst); shutil.copy(src, f"{m.INP}/{name}")
    shutil.copy(post(orig(name, pr, "hybrid/i2i", V2, denoise=dn, seed=seed))[0], dst)

def score(p):
    r = qc.check(p); return dict(sface_v2=r["id"], safe=qc.safety(p)["ok"])

def gen():
    for k, im in IM.items():
        dst = f"{O}/raw/{k}.png"
        if os.path.exists(dst): continue
        t = time.time(); shutil.copy(post(m.wf_photo(prompt(im), f"hybrid/{k}", V4, w=W, h=HH, seed=im["seed"]))[0], dst)
        log[k] = dict(category=im["category"], seed=im["seed"], raw=score(dst), t_raw=round(time.time() - t, 1)); save(); print(k, log[k], flush=True)

def sweep(ids):
    for k in ids:
        for dn in (0.35, 0.50, 0.65, 0.80):
            dst = f"{O}/sweep/{k}_d{int(dn * 100)}.png"
            if not os.path.exists(dst):
                t = time.time(); v2_img2img(f"{O}/raw/{k}.png", dst, prompt(IM[k]), dn, IM[k]["seed"])
                log.setdefault(k, {}).setdefault("sweep", {})[str(dn)] = dict(**score(dst), t=round(time.time() - t, 1)); save()
        print(k, log[k].get("sweep"), flush=True)
    sheet([f"{O}/raw/{k}.png" for k in ids], O + "/sweep_inputs.jpg", cols=len(ids), w=300, labels=ids)
    fs = [f"{O}/sweep/{k}_d{d}.png" for k in ids for d in (35, 50, 65, 80)]
    sheet(fs, O + "/sweep_sheet.jpg", cols=4, w=300, labels=[os.path.basename(f)[:-4] for f in fs])

def route(dn):
    R = json.load(open(O + "/routing.json"))
    for k, r in R.items():
        src, dst, pr = f"{O}/raw/{k}.png", f"{O}/refined/{k}.png", prompt(IM[k]); t = time.time()
        if r["route"] == "accept": continue
        if r["route"] == "facefix": shutil.copy(src, dst); v2_facefix(dst, pr)
        elif r["route"] == "img2img": v2_img2img(src, dst, pr, float(dn), IM[k]["seed"])
        elif r["route"] == "regen":                       # bounded: 2 new V4 seeds, gate by eye afterwards
            for j in (1, 2):
                d2 = f"{O}/regen/{k}_r{j}.png"
                if not os.path.exists(d2): shutil.copy(post(m.wf_photo(pr, f"hybrid/{k}_r{j}", V4, w=W, h=HH, seed=IM[k]["seed"] + 100 * j))[0], d2)
                log[k].setdefault("regen", {})[f"r{j}"] = score(d2)
        if os.path.exists(dst): log[k]["refined"] = score(dst)
        log[k]["route"] = r["route"]; log[k]["t_route"] = round(time.time() - t, 1); save(); print(k, r["route"], log[k].get("refined"), flush=True)

def report():
    ids = list(IM); F = json.load(open(O + "/final.json")) if os.path.exists(O + "/final.json") else {}
    for i in range(0, 18, 6):
        part = ids[i:i + 6]; fs, lb = [], []
        for k in part:
            after = F.get(k, {}).get("file") or (f"{O}/refined/{k}.png" if os.path.exists(f"{O}/refined/{k}.png") else f"{O}/raw/{k}.png")
            fs += [f"{O}/raw/{k}.png", after]; lb += [f"{k} V4 raw", f"{k} {F.get(k, {}).get('status', '?')} {F.get(k, {}).get('via', '')}"]
        sheet(fs, f"{O}/before_after_{i // 6 + 1}.jpg", cols=4, w=320, labels=lb)
    t_total = sum(x.get("t_raw", 0) + x.get("t_route", 0) + sum(s.get("t", 0) for s in x.get("sweep", {}).values()) for x in log.values())
    acc = [k for k, x in F.items() if x.get("status") == "accepted"]
    rep = dict(raw_accept=sum(1 for x in F.values() if x.get("via") == "raw"), facefix_recovered=sum(1 for x in F.values() if x.get("via") == "v2_facefix" and x.get("status") == "accepted"),
               img2img_recovered=sum(1 for x in F.values() if x.get("via") == "v2_img2img" and x.get("status") == "accepted"),
               regen_recovered=sum(1 for x in F.values() if x.get("via") == "v4_regen" and x.get("status") == "accepted"),
               final_accept=len(acc), total=len(ids), gpu_seconds=round(t_total, 1), gpu_usd_h=GPU_USD_H,
               usd_per_accepted=round(t_total / 3600 * GPU_USD_H / max(1, len(acc)), 4),
               per_category={c: f"{sum(1 for k in acc if IM[k]['category'] == c)}/3" for c in sorted({im['category'] for im in E['images']})},
               failures={k: x.get("reasons") for k, x in F.items() if x.get("status") != "accepted"})
    json.dump(rep, open(O + "/report.json", "w"), indent=1); print(json.dumps(rep, indent=1))

if __name__ == "__main__":
    a = sys.argv[1:]
    {"gen": lambda: gen(), "sweep": lambda: sweep(a[1:]), "route": lambda: route(a[1]), "report": lambda: report()}[a[0]]()
