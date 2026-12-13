"""Qira Valen character reference candidates: v4 step 2500 @1.0 + Realstagram 0.4, 8 steps, cfg 1, 1024x1280. No v2, no face fix."""
import os, json, shutil
import mira3 as m
from mira2 import post, sheet
O = m.W + "/qira/reference"; os.makedirs(O, exist_ok=True)
COMMON = "Same woman as the character reference, consistent facial identity, consistent body proportions, natural skin texture, visible pores, realistic hair strands, subtle imperfections, authentic iPhone photography, candid Instagram lifestyle photography, natural lighting, realistic hands, unretouched appearance."
PR = "zmira, close-up photo, facing the camera, looking at the camera, eye-level, soft smile, head and shoulders, with a chin-length bob, wearing a plain white T-shirt, bright apartment with a window background, natural window lighting. " + COMMON
L = [("mira_v4_s2500.safetensors", 1.0), (m.REAL, 0.4)]
for s in range(9001, 9007):
    d = f"{O}/ref_{s}.png"
    if not os.path.exists(d): shutil.copy(post(m.wf_photo(PR, f"qira/ref_{s}", L, w=1024, h=1280, seed=s))[0], d)
json.dump(dict(prompt=PR, loras=L, steps=8, cfg=1, size=[1024, 1280], seeds=list(range(9001, 9007))), open(O + "/reference.json", "w"), indent=1)
fs = sorted(f for f in os.listdir(O) if f.endswith(".png")); sheet([f"{O}/{f}" for f in fs], O + "/ref_sheet.jpg", cols=3, w=360, labels=[f[:-4] for f in fs])
print("REF DONE")
