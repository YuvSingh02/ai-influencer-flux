# Mira identity references: APPROVED (owner, Dec 14, 2026)

These references define Mira's core identity. **The training dataset is not final.**

| Role | Candidate | Source |
|---|---|---|
| Primary face | C24 | `mira-lora/v2/dataset_v2/121.png` |
| Primary face | C02 | `.../007.png` |
| Primary face | C14 | `.../073.png` |
| Primary face | C01 | `.../001.png` |
| Primary face | C03 | `.../011.png` |
| Body proportions | C18 | `.../095.png` |
| Side profile | C09 | `.../062.png` |
| Over the shoulder | C34 | `.../162.png` |

## Candidate decisions

- **Rejected:** C06, C07, C15, C16, C29, C32, C33, C35, C36, C39
- **On hold:** C08, C25, C26, C30
- **Retained:** C38, and all other candidates not listed above

## Where the files are

- **HF:** `yuvraj1205/mira-flux-lora/identity/refs_approved_2026-12-14/`. Its `images/` folder holds byte-identical copies of the sources (sha256 checked), and `approved_refs.json` lists them.
- **Evidence:** `refs_2026-12-14/REPORT.md`.

## Body references: APPROVED (owner, Dec 14, 2026)

| Rank | Candidate | Use |
|---|---|---|
| 1 | **C18** (`.../095.png`) | Primary body reference |
| 2 | C22 (`.../106.png`) | Waist-to-hip shape |
| 3 | C31 (`.../151.png`) | Bust and waist, close camera |
| 4 | C10 (`.../064.png`) | Shoulders and bust, close mirror |
| 5 | C11 (`.../069.png`) | Near-full-length silhouette (jacket) |

Each reference was measured against Mira's face size. C18's values are the targets:

| Measure | C18 |
|---|---|
| Shoulder width ÷ face width | 2.63 |
| Waist ÷ shoulder width | 0.61 |
| Waist ÷ hip width | 0.69 |

- **Files:** HF `identity/body_refs_approved_2026-12-14/`, with images, overlays, `body_scores.csv` and `body_refs.json`.
- **Evidence:** `body_2026-12-14/REPORT.md`.
