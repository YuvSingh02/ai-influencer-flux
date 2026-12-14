"""Turn scores.csv + the by-eye notes below into audit.csv (one row per image, tier + reasons).
Tiers: CANDIDATE (passes all checks), REVIEW (near-miss: owner decides), DUPLICATE (exact copy of a kept image), REJECT."""
import csv, json, os
D = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(f"{D}/scores.csv")))
dups = json.load(open(f"{D}/dups.json"))
copy_of = {p["b"]: p["a"] for p in dups if p["a"].startswith("V2/") and p["phash_dist"] == 0 and (p["face_cos"] or 0) >= 0.999}
f = lambda x: float(x) if x not in ("", None) else None

V1_LOOK = "V1 design look: narrower/longer face, slimmer build and smaller bust, long hair, nose ring in some - not the approved V2 face/body"
V4_DRIFT = "identity drift by eye: Western features, lighter hazel/grey-green eyes (iris L ~27 vs V2 ~14), heavier brows, short blunt bob - not V2 Mira"
EYE = {  # by-eye notes per image number (n)
    1: "frontal SFace 0.458 < 0.47", 2: "different face (wider-set eyes, no freckles); SFace 0.427",
    8: "frontal SFace 0.386 (surprised expression)", 22: "frontal SFace 0.448 (laughing)", 25: "SFace 0.419",
    31: "frontal SFace 0.468", 32: "SFace 0.145; face reads older/different", 37: "design reference headshot (ref.png), studio lighting",
    16: "profile: SFace not valid; by eye the V1 girl", 20: "profile: SFace not valid; by eye the V1 girl",
    45: "SFace 0.09 is a detector miss (phone covers half the face); by eye pass", 46: "side profile; by eye pass",
    62: "laughing three-quarter; by eye pass", 72: "black neck band reads like a choker - check by eye; SFace 0.475 ok",
    71: "over-shoulder three-quarter; by eye pass",
    121: "back view; body slimmer than V2 (narrow hips/legs)", 131: "back view, no face; body close to V2 but hair is a shorter blunt bob",
    145: "back view; legs/hips slimmer than V2", 132: "profile; face shape differs from V2",
    149: "extreme low angle, face soft/small", 155: "extreme low angle, face soft/small", 159: "extreme low angle, face very soft",
    160: "top-down, face small", 161: "barefoot walk; face small and soft", 78: "face small/soft (sharp 19)", 79: "profile; face differs",
    138: "hands on cheeks OK; face/eyes differ", 164: "tears; face/eyes differ",
}
REVIEW_V1 = {3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 26, 27, 28, 29, 30, 33, 34, 35, 36, 37}
out = []
for r in rows:
    n = int(r["n"]); s = r["set"]; reasons = []
    if r["id"] in copy_of:
        tier = "DUPLICATE"; reasons.append(f"exact copy of {copy_of[r['id']]} (pHash 0, face cos 1.0)")
    elif s == "V2":
        tier = "CANDIDATE"; reasons.append("approved V2 identity anchor; passes identity, body, eye colour, anatomy, realism by eye")
    elif s == "V1":
        tier = "REVIEW" if n in REVIEW_V1 else "REJECT"; reasons.append(V1_LOOK)
    else:
        tier = "REVIEW" if n == 131 else "REJECT"; reasons.append(V4_DRIFT if n not in (121, 131, 145) else "no face - identity cannot be checked")
    if n in EYE: reasons.append(EYE[n])
    sf = f(r["sharp_face"]); fp = f(r["face_px"])
    if sf is not None and sf < 30 and tier != "DUPLICATE": reasons.append(f"face soft (Laplacian {sf:.0f})")
    if f(r["eye_dE"]) and f(r["eye_dE"]) > 20 and tier != "DUPLICATE": reasons.append(f"eye colour flag dE {r['eye_dE']}")
    o = dict(r); o.update(tier=tier, reasons=" | ".join(reasons), copy_of=copy_of.get(r["id"], "")); out.append(o)
keys = list(rows[0].keys()) + ["tier", "reasons", "copy_of"]
with open(f"{D}/audit.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(out)
from collections import Counter
print(Counter((o["set"], o["tier"]) for o in out))
