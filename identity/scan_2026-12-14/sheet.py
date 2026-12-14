"""Shortlist contact sheets (PROPOSED / REVIEW) from shortlist.json. Run on the box after scan.py score."""
import csv, json, os
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); O = "/workspace/scan"
S = json.load(open(f"{HERE}/shortlist.json"))
rows = {r["n"]: r for r in csv.DictReader(open(f"{O}/scores.csv"))}; loc = {r["path"]: r["local"] for r in json.load(open(f"{O}/sources.json"))}
F = lambda s, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), s)
for tier in ["PROPOSED", "REVIEW"]:
    it = [i for i in S["items"] if i["tier"] == tier]; C, W, H = 6, 300, 450; R = (len(it) + C - 1) // C
    sh = Image.new("RGB", (C * W, R * (H + 44) + 50), "black"); d = ImageDraw.Draw(sh)
    d.text((10, 12), "Mira scan shortlist - %s (NOT final, owner approval needed)" % tier, fill="white", font=F(26, True))
    for k, i in enumerate(it):
        r = rows[str(i["n"])]; im = Image.open(loc[r["path"]]).convert("RGB"); im.thumbnail((W, H)); x, y = (k % C) * W, 50 + (k // C) * (H + 44)
        sh.paste(im, (x + (W - im.width) // 2, y)); d.text((x + 4, y + 4), "S%04d" % i["n"], fill="yellow", font=F(24, True), stroke_width=3, stroke_fill="black")
        c = [s.strip() for s in i["category"].split("|")]
        d.text((x + 4, y + H + 2), (c[0][:26] + " | " + c[-1][:12]), fill="yellow", font=F(14)); d.text((x + 4, y + H + 22), c[1][:38], fill="yellow", font=F(14))
    sh.save(f"{O}/shortlist_sheet_{tier.lower()}.jpg", quality=88)
print("sheets ok")
