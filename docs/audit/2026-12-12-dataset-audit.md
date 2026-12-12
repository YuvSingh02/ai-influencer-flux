# Dataset audit for a new Mira LoRA (2026-12-12, CPU only)

Sets: v2 (`mira-lora/v2/dataset_v2`), v3 (`v3/dataset_v3`), v3.1 (`v3/dataset_v3b`), Bank12 (`mira-flux-lora/bank/mira/validation`).
Script: `bank/audit.py`. Full per-image table, sheets: private HF `yuvraj1205/mira-flux-lora/audit/2026-12-12/`
(`report.json`, `coverage.md`, `combined_usable.jpg`, `combined_rejected.jpg`).

Identity test: studio face gate (SFace mean vs the 40 approved v2 photos), usable >= 0.47 (= worst approved v2 photo).
Head view from face landmarks; shot size, emotion, pose and camera height from captions (Bank12 from its run.json).
48 duplicate files were found (v3.1 reuses 48 v3 images) and are counted once.

## Summary
| Set | Unique images | Usable (>= 0.47) | Borderline 0.42-0.47 (owner's eye) |
|---|---|---|---|
| v2 | 40 | 40 | - |
| v3 | 48 | 16 | 22 |
| v3.1 | 19 | 0 | 2 |
| Bank12 | 24 | 8 (6 masters + 2 back views) | 3 (sad 0.445, surprised 0.438, sad/surprised seed a ~0.40) |
| **Total** | **131** | **64** | ~27 |

## Coverage of the 64 usable images
| Need (owner list) | Have | Gap |
|---|---|---|
| Front view | 55 | ok |
| Three-quarter view | 6 (5 v2, 1 v3) | **thin** - 13 more v3 three-quarter images are borderline (0.41-0.45) |
| Side / profile | 1 | **missing** (Bank12 side views 0.23: checker can't read profiles; owner's eye) |
| Back view | 2 (Bank12) | **thin** |
| Low angle | 0 | **missing** (2 v3 + 2 Bank12 exist, all fail the face gate) |
| High / top angle | 0 | **missing** (2 Bank12, fail) |
| Close-up / medium / full body | 23 / 16 / 25 | ok |
| Neutral / soft smile | ~53 | ok (too many - dataset is mostly calm, front-facing) |
| Happy / laughing / big smile | 2 | **missing** |
| Angry | 0 | **missing** |
| Sad | 0 | **missing** (Bank12 sad 0.445 borderline) |
| Surprised | 1 | **missing** |
| Standing / sitting / walking | 5 / 7 / 4 | thin (many v2 are selfies: 20 selfie / mirror selfie) |

## What this means
- Usable identity data = v2 (40) + 16 v3 + 8 Bank12: calm, front-facing, eye-level. A LoRA trained only on these will
  stay front-facing and calm (the same limit v2 has today).
- The missing categories are exactly the hard ones: side, low, high, strong emotions. Existing generations of these
  all fail the face gate, partly from real drift (v3 / v3.1 known drift) and partly because the checker cannot judge
  profiles and strong expressions.
- v3.1 adds nothing (0 usable; its 48 v3 images are duplicates).
- The ~27 borderline images (mostly v3 three-quarter and expression shots, Bank12 sad/surprised) are the cheapest
  possible additions: they need the owner's eye, not GPU.

## Owner decisions needed before any GPU spend
1. Review `combined_rejected.jpg` and pick borderline images that look like Mira (adds three-quarter and emotions for free).
2. Decide whether Bank12 angles (side, low, high) and emotions that look right by eye may be used despite their face scores.
3. For what is still missing after 1-2, choose how to create it (no generation until approved).
