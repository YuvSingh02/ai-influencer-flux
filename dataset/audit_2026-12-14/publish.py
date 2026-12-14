"""Build candidate/review sheets + manifest, and copy full-res CANDIDATE images to a separate HF folder.
Existing datasets are only read. Run on the box from /workspace (needs /workspace/audit2 from audit2.py).
  python publish.py build     # -> /workspace/audit2/pub/{images/, manifest.json, manifest.csv, sheets/}
  python publish.py upload    # -> HF yuvraj1205/mira-flux-lora dataset/candidates_audit_2026-12-14/
"""
import os, sys, csv, json, shutil, hashlib
A = "/workspace/audit2"; D = os.path.dirname(os.path.abspath(__file__)); P = f"{A}/pub"
REPO = "yuvraj1205/mira-flux-lora"; DEST = "dataset/candidates_audit_2026-12-14"

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

def sheet(items, path, title):
    from PIL import Image, ImageDraw, ImageFont
    F = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)
    C, S = 5, 400; R = (len(items) + C - 1) // C
    sh = Image.new("RGB", (C * S, R * (S + 34) + 60), "black"); d = ImageDraw.Draw(sh)
    d.text((10, 14), title, fill="white", font=F(30, True))
    for i, (lab, sub, p) in enumerate(items):
        im = Image.open(p).convert("RGB"); im.thumbnail((S, S)); x, y = (i % C) * S, 60 + (i // C) * (S + 34)
        sh.paste(im, (x + (S - im.width) // 2, y))
        d.text((x + 8, y + 6), lab, fill="yellow", font=F(30, True), stroke_width=3, stroke_fill="black")
        d.text((x + 6, y + S + 6), sub[:40], fill="yellow", font=F(17))
    sh.save(path, quality=88)

def build():
    rows = list(csv.DictReader(open(f"{D}/audit.csv"))); src = {f"{s['set']}/{s['file']}": s for s in json.load(open(f"{A}/sources.json"))}
    shutil.rmtree(P, ignore_errors=True); os.makedirs(f"{P}/images"); os.makedirs(f"{P}/sheets")
    man, cand, rev = [], [], []
    for r in rows:
        if r["tier"] not in ("CANDIDATE", "REVIEW"): continue
        p = f"{A}/src/{r['set']}/{r['file']}"; cap = os.path.splitext(p)[0] + ".txt"
        cap = open(cap).read().strip() if os.path.exists(cap) else ""
        s = src[r["id"]]
        if r["tier"] == "CANDIDATE":
            cid = f"C{len(cand) + 1:02d}"; name = f"{cid}__{r['set']}_{r['file']}"; shutil.copy(p, f"{P}/images/{name}")
            cand.append((cid, f"#{r['n']} {r['id']}", p))
            man.append(dict(candidate_id=cid, file=name, status="CANDIDATE - pending owner approval", audit_n=int(r["n"]),
                            source_repo=s["repo"], source_path=s["path"], source_revision=s["revision"], source_sha256=s["sha256"] or sha(p),
                            width=int(r["w"]), height=int(r["h"]), caption=cap,
                            scores={k: r[k] for k in ["id_mean", "id_max", "yaw", "pitch", "roll", "face_px", "eye_dE", "eye_L", "sharp_face", "sharp_img", "phash"]},
                            notes=r["reasons"], owner_decision=""))
        else:
            rev.append((f"#{r['n']}", r["id"], p))
    json.dump(dict(status="CANDIDATE - NOT FINAL. Every image needs owner approval (fill owner_decision).",
                   audit="github.com/YuvSingh02/ai-influencer-flux dataset/audit_2026-12-14", count=len(man), images=man),
              open(f"{P}/manifest.json", "w"), indent=1)
    with open(f"{P}/manifest.csv", "w", newline="") as fh:
        k = ["candidate_id", "file", "status", "audit_n", "source_repo", "source_path", "source_revision", "source_sha256", "width", "height", "caption", "notes", "owner_decision"]
        w = csv.DictWriter(fh, k, extrasaction="ignore"); w.writeheader(); w.writerows(man)
    for i in range(0, len(cand), 20):
        sheet(cand[i:i + 20], f"{P}/sheets/candidates_{i // 20 + 1:02d}.jpg", f"CANDIDATES {i + 1}-{min(i + 20, len(cand))} of {len(cand)} - NOT FINAL, owner approval needed")
    for i in range(0, len(rev), 20):
        sheet(rev[i:i + 20], f"{P}/sheets/review_{i // 20 + 1:02d}.jpg", f"REVIEW tier {i + 1}-{min(i + 20, len(rev))} of {len(rev)} - owner decides (not candidates)")
    for f in ["audit.csv", "METHODOLOGY.md", "COVERAGE.md"]: shutil.copy(f"{D}/{f}", f"{P}/{f}")
    open(f"{P}/README.md", "w").write(
        "# Mira candidate images (audit 2026-12-14)\n\n**STATUS: CANDIDATE, NOT FINAL.** Do not train on this until the owner has approved every image "
        "(`owner_decision` in manifest.csv).\n\n`images/` holds full-resolution copies of the candidates. They are byte-identical to the sources, which are "
        "listed in `manifest.json` (`source_repo`, `source_path`, `source_revision`, `source_sha256`). The original datasets were not changed.\n\n"
        "The method, scores and every rejection reason are in `METHODOLOGY.md` and `audit.csv`, and in GitHub `YuvSingh02/ai-influencer-flux` "
        "`dataset/audit_2026-12-14/`. Coverage and gaps are in `COVERAGE.md`. REVIEW-tier images are shown in `sheets/review_*.jpg` only. "
        "They were not copied here.\n")
    print("built", len(man), "candidates,", len(rev), "review")

def upload():
    from huggingface_hub import HfApi
    HfApi().upload_folder(folder_path=P, repo_id=REPO, path_in_repo=DEST, commit_message="audit 2026-12-14: candidate images (NOT final) + metadata")
    print("uploaded to", REPO, DEST)

if __name__ == "__main__":
    {"build": build, "upload": upload}[sys.argv[1]]()
