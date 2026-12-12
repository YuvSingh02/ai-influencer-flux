# Reference Bank Validation Test (12 images) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the approved 12-image validation test of Mira's reference bank (Approach A) on one rented GPU, inside the
all-in cost cap, and save every workflow, model version, seed, score and decision for reproducibility.

**Architecture:** A small standalone Python package `bank/` (no imports from the studio repo, so it works for any
character) drives a local ComfyUI through its HTTP API. Each stage loads an official workflow JSON saved in the repo,
changes only the inputs the design allows (image, prompt, seed, camera angle), runs it, and records everything in a
run manifest. Pure logic (config, angle table, pass rule, body ratios, cost cap) is unit-tested on CPU before any GPU
is rented; GPU tasks are run once, gated, under the cap.

**Tech Stack:** Python 3.12 (ComfyUI venv), ComfyUI >= 0.41 HTTP API, pytest, PyYAML, OpenCV (YuNet + SFace),
rtmlib (Wholebody), NudeNet, huggingface_hub, Pillow.

**Spec:** `docs/superpowers/specs/2026-12-12-reference-bank-design.md` (approved 2026-12-12 with four corrections).

## Global Constraints
- Official workflows with their published settings; change only: input image, prompt text, seed, camera angle values.
- Workflows: Z-Image Turbo official (8 steps, cfg 1); `templates-qwen_multiangle` (QwenMultiangleCameraNode,
  qwen_image_edit_2511_bf16, Lightning-4steps LoRA 1.0, multiple-angles LoRA 1.0); `image_qwen_image_edit_2511`.
- Every angle and emotion image is made from a Stage 1 master, never from another edited image.
- 2 fixed seeds per image; the better one is kept; both shown on the review sheet.
- Face pass >= 0.45 (SFace vs the 40 approved v2 photos); face-checkable images: #1 #2 #3 #4 #7 #8 #9 #10 #11 #12.
- Body ratio tolerance +-10% per the design's per-view table; #7 #8 flagged only beyond +-25%.
- All-in cap for this session: 2.5 instance-hours and $2.00 (GPU + storage + bandwidth). Stop at the cap.
- Host rules: RTX 6000 Ada 48 GB, GPU <= $0.75/h, storage <= $0.20/GB/month, download <= $5/TB, disk 150 GB, reliability >= 98%.
- No LoRA training. No parameter tuning. Fallbacks only from the design's section 7 ladder.
- Images never go to GitHub (public); images + manifest go to private HF `yuvraj1205/mira-flux-lora/bank/mira/validation/`.
- Tokens: HF_TOKEN only from the instance environment; never printed, logged or committed.

## Review Focus
1. A template whose node ids or input names differ from what the code expects -> the run must fail loudly at gate 0c with the missing id/input named, never silently run with defaults. (Task 3 test `test_set_inputs_unknown_node_raises`.)
2. A face not detected (no face / tiny face) on a face-checkable image -> counted as a face-check fail with reason "no face", not skipped. (Task 4 test `test_face_none_counts_as_fail`.)
3. Body keypoints missing (feet out of frame, sitting) -> that ratio is reported "not measurable", and an image whose required ratio cannot be measured fails the body check rather than passing. (Task 4 test `test_required_ratio_missing_fails`.)
4. Cost cap reached in the middle of a stage -> runner stops before submitting the next job and still writes the manifest. (Task 5 test `test_runner_stops_at_cap_and_writes_manifest`.)
5. Re-running the session after a crash -> images already finished (file + manifest entry present) are not regenerated, so spend is not doubled. (Task 5 test `test_resume_skips_done_images`.)

---

## File Structure
| File | Responsibility |
|---|---|
| `bank/__init__.py` | package marker |
| `bank/config.py` | load `characters/<name>.yaml` + `bank/emotions.yaml`; dataclasses |
| `bank/plan12.py` | the 12-image table, camera angle values, pass rule |
| `bank/comfy.py` | ComfyUI HTTP client: load template JSON, set inputs by node id, submit, wait, return output paths |
| `bank/checks.py` | face score, body ratios + per-view comparison, safety |
| `bank/manifest.py` | environment capture (versions, commits, SHA256), per-image records, spend log, cost cap |
| `bank/run_validation.py` | CLI: gates 0a/0b/0c, stages 1-3, ladder, sheet, upload |
| `bank/setup_bank.sh` | downloads only the files the templates name (gate 0b) |
| `bank/workflows/*.json` | saved official templates (UI + API format) |
| `characters/mira.yaml` | Mira's settings (LoRA, trigger, identity line, reference photos source) |
| `bank/emotions.yaml` | the 4 emotion prompts + 1 pre-written stronger alternative each |
| `tests/test_*.py` | CPU-only unit tests |
| `bank/README.md` | copy-paste run guide for a fresh GPU, for any character |

---

### Task 1: Character config, emotion prompts and the 12-image table

**Files:**
- Create: `bank/__init__.py`, `bank/config.py`, `bank/plan12.py`, `characters/mira.yaml`, `bank/emotions.yaml`
- Test: `tests/test_config.py`, `tests/test_plan12.py`

**Interfaces:**
- Produces:
  - `load_character(name: str, root: str = ".") -> Character` with fields `name, base_model, lora_file, lora_hf_repo, lora_strength, trigger, identity_line, ref_photos_hf_path, master_size: dict[str, tuple[int,int]]`
  - `load_emotions(path: str = "bank/emotions.yaml") -> dict[str, dict]` each `{"prompt": str, "stronger": str}`
  - `PLAN12: list[Shot]` where `Shot(id: int, kind: str  # "master"|"angle"|"emotion", source: int|None, pose: str, framing: str, view: str, h_angle: int|None, v_angle: int|None, emotion: str)`
  - `FACE_CHECKABLE: set[int]`, `SEEDS: dict[int, tuple[int,int]]`
  - `passes(face: dict[int, float|None], body_ok: dict[int, bool], owner_ok: bool) -> tuple[bool, list[str]]`

- [ ] **Step 1: Write the failing tests**
```python
def test_mira_config():
    c = load_character("mira")
    assert c.lora_file == "mira_v2.safetensors" and c.trigger == "zmira" and c.lora_strength == 1.0
    assert c.base_model == "z_image_turbo_bf16.safetensors"
def test_emotions_have_prompt_and_stronger():
    e = load_emotions()
    assert set(e) == {"happy", "angry", "sad", "surprised"}
    assert all(v["prompt"] and v["stronger"] and "white background" in v["prompt"] for v in e.values())
def test_plan12_shape():
    assert [s.id for s in PLAN12] == list(range(1, 13))
    assert all(s.source == 1 for s in PLAN12 if s.id in (4, 5, 6, 7, 8))
    assert all(s.source == 3 for s in PLAN12 if s.id in (9, 10, 11, 12))
    assert {(s.id, s.h_angle, s.v_angle) for s in PLAN12 if s.kind == "angle"} == {(4,45,0),(5,90,0),(6,180,0),(7,0,-30),(8,0,60)}
    assert FACE_CHECKABLE == {1,2,3,4,7,8,9,10,11,12}
    assert all(len(set(v)) == 2 for v in SEEDS.values()) and set(SEEDS) == set(range(1, 13))
def test_pass_rule():
    face = {i: 0.5 for i in FACE_CHECKABLE}; body = {i: True for i in (1,2,4,5,6)}
    assert passes(face, body, True)[0]
    face2 = dict(face); face2[1] = face2[2] = 0.40; assert passes(face2, body, True)[0]        # 8/10
    face3 = dict(face2); face3[3] = None; ok, why = passes(face3, body, True); assert not ok and "7/10" in why[0]
    assert not passes(face, {**body, 4: False}, True)[0]
    assert not passes(face, body, False)[0]
```

- [ ] **Step 2: Run `pytest tests/test_config.py tests/test_plan12.py -v`** — Expected: FAIL (modules missing).

- [ ] **Step 3: Implement** `bank/config.py` (PyYAML + dataclasses) and `bank/plan12.py` with the table exactly as the design's section 6 (#1 standing/full/front, #2 sitting/full/front, #3 close-up/front, #4-#8 angles from #1, #9-#12 happy/angry/sad/surprised from #3, all masters neutral). `SEEDS[i] = (1000 + 10*i, 1001 + 10*i)`. Body-checked images for `passes`: 1, 2, 4, 5, 6 (#5 and #6 carry the owner's eye result in `body_ok`). Face None counts as a fail. Write `characters/mira.yaml` (master sizes: full 896x1344, close 1024x1280; `ref_photos_hf_path: yuvraj1205/mira-lora:v2/dataset_v2`) and `bank/emotions.yaml` (each prompt: "Change only her facial expression to <X>: <face description>. Keep her face, hair, body, clothes and the white background exactly the same.").

- [ ] **Step 4: Run the tests** — Expected: PASS.

- [ ] **Step 5: Commit** `git add bank/ characters/ tests/ && git commit -m "feat(bank): character config, emotion prompts, 12-image plan and pass rule"`

---

### Task 2: Checks (face, body ratios per view, safety)

**Files:**
- Create: `bank/checks.py`
- Test: `tests/test_checks.py`

**Interfaces:**
- Produces:
  - `RATIOS = ("shoulder_hip", "leg_torso", "shoulder_height")`
  - `VIEW_RATIOS: dict[str, tuple[str, ...]]` = `{"front_stand": all three, "front_sit": ("shoulder_hip",), "three_quarter": ("leg_torso",), "side": ("leg_torso",), "back": ("shoulder_hip",), "low": (), "high": ()}`
  - `ratios_from_keypoints(kp: np.ndarray[17,2], sc: np.ndarray[17], thr: float = 0.5) -> dict[str, float|None]` (COCO-17 indices; None when any needed point is below thr)
  - `compare_body(r: dict, ref: dict, view: str, tol: float = 0.10, flag_tol: float = 0.25) -> dict` → `{"ok": bool, "checked": {name: dev}, "missing": [names], "flag": bool}`
  - `face_score(path: str, refs: list) -> float|None` (YuNet + SFace mean cosine; None when no face)
  - `body_keypoints(path: str) -> tuple[np.ndarray, np.ndarray]|None` (rtmlib Wholebody, largest person)
  - `safety_ok(path: str) -> tuple[bool, str]` (NudeNet, classes and threshold 0.35 as the studio gate)

- [ ] **Step 1: Write the failing tests** (CPU, synthetic keypoints)
```python
def _kp(sh=0.4, hip=0.3, leg=0.5, torso=0.3):   # build a standing skeleton with these widths/lengths
    ...
def test_ratios_basic():
    r = ratios_from_keypoints(*_kp()); assert abs(r["shoulder_hip"] - 0.4/0.3) < 1e-6
def test_compare_front_within_10pct():
    ref = ratios_from_keypoints(*_kp()); r = ratios_from_keypoints(*_kp(sh=0.43))   # +7.5% shoulders
    assert compare_body(r, ref, "front_stand")["ok"]
def test_compare_front_outside_10pct():
    ref = ratios_from_keypoints(*_kp()); r = ratios_from_keypoints(*_kp(sh=0.46))   # +15%
    assert not compare_body(r, ref, "front_stand")["ok"]
def test_three_quarter_ignores_widths():
    ref = ratios_from_keypoints(*_kp()); r = ratios_from_keypoints(*_kp(sh=0.25))   # foreshortened shoulders
    assert compare_body(r, ref, "three_quarter")["ok"]
def test_required_ratio_missing_fails():
    ref = ratios_from_keypoints(*_kp()); kp, sc = _kp(); sc[15:17] = 0.1          # ankles not visible
    assert not compare_body(ratios_from_keypoints(kp, sc), ref, "front_stand")["ok"]
def test_low_high_flag_only():
    ref = ratios_from_keypoints(*_kp()); r = ratios_from_keypoints(*_kp(leg=0.8))
    out = compare_body(r, ref, "low"); assert out["ok"] and out["flag"]
def test_face_none_counts_as_fail():
    assert passes({i: (None if i == 1 else 0.5) for i in FACE_CHECKABLE}, {i: True for i in (1,2,4,5,6)}, True)[0]  # 9/10 still passes
    assert not passes({i: (None if i in (1,2,3) else 0.5) for i in FACE_CHECKABLE}, {i: True for i in (1,2,4,5,6)}, True)[0]
```

- [ ] **Step 2: Run `pytest tests/test_checks.py -v`** — Expected: FAIL.

- [ ] **Step 3: Implement** the pure functions first; `face_score`, `body_keypoints`, `safety_ok` load models lazily (YuNet/SFace onnx from `/workspace/ComfyUI/models/onnx/`, as in setup_v5) so importing `bank.checks` on CPU needs no models. Ratio definitions: shoulder_hip = |L-R shoulder| / |L-R hip|; leg_torso = mean(hip→ankle) / (mid-shoulder→mid-hip); shoulder_height = |L-R shoulder| / (nose→mid-ankle).

- [ ] **Step 4: Run the tests** — Expected: PASS.

- [ ] **Step 5: Commit** `git commit -m "feat(bank): face, per-view body ratio and safety checks"`

---

### Task 3: ComfyUI client and saved official workflows

**Files:**
- Create: `bank/comfy.py`, `bank/workflows/` (filled at gate 0a on the GPU: `zimage_turbo.json`, `qwen_multiangle.json`, `qwen_edit_2511.json`, each with `.api.json`)
- Test: `tests/test_comfy.py`

**Interfaces:**
- Produces:
  - `load_api(name: str) -> dict` (reads `bank/workflows/<name>.api.json`)
  - `set_inputs(wf: dict, changes: dict[str, dict]) -> dict` — `changes = {node_id: {input_name: value}}`; returns a deep copy; raises `KeyError` naming the node id / input when it does not exist (never adds inputs)
  - `find_node(wf: dict, class_type: str) -> str` — the single node id of that class; raises if 0 or >1
  - `run(wf: dict, timeout_s: int = 900) -> list[str]` — submit to `http://127.0.0.1:{18188|8188}/prompt`, poll `/history`, return output image paths; raise on ComfyUI error with its message
  - `STAGE_EDITS: dict[str, dict]` — for each workflow, which class_types/inputs the runner may change (Z-Image: CLIPTextEncode.text, KSampler.seed, EmptySD3LatentImage width/height, LoraLoaderModelOnly lora_name/strength; multiangle: LoadImage.image, QwenMultiangleCameraNode horizontal_angle/vertical_angle, KSampler.seed; edit: LoadImage.image, TextEncodeQwenImageEditPlus.prompt, KSampler.seed)

- [ ] **Step 1: Write the failing tests** (fixture: the multiangle API JSON excerpt from comfy.org, nodes `1` LoadImage, `4:...` QwenMultiangleCameraNode, a KSampler)
```python
def test_set_inputs_changes_copy_only(): ...           # original unchanged, copy has new horizontal_angle 90
def test_set_inputs_unknown_node_raises():
    with pytest.raises(KeyError, match="99"): set_inputs(WF, {"99": {"seed": 1}})
def test_set_inputs_unknown_input_raises():
    with pytest.raises(KeyError, match="zoomz"): set_inputs(WF, {find_node(WF, "QwenMultiangleCameraNode"): {"zoomz": 1}})
def test_find_node_unique(): ...                        # finds the camera node; raises on a class that appears twice
def test_only_allowed_edits(): ...                      # STAGE_EDITS rejects changing e.g. KSampler.steps
```

- [ ] **Step 2: Run `pytest tests/test_comfy.py -v`** — Expected: FAIL.

- [ ] **Step 3: Implement** `bank/comfy.py` with urllib only (no extra deps). `set_inputs` also checks the change against `STAGE_EDITS` and raises `PermissionError("not allowed: <class>.<input>")` otherwise.

- [ ] **Step 4: Run the tests** — Expected: PASS.

- [ ] **Step 5: Commit** `git commit -m "feat(bank): ComfyUI client with guarded input edits"`

---

### Task 4: Manifest, spend log and cost cap

**Files:**
- Create: `bank/manifest.py`
- Test: `tests/test_manifest.py`

**Interfaces:**
- Produces:
  - `Spend(gpu_per_h: float, storage_per_gb_month: float, disk_gb: int, bw_per_tb: float, start_ts: float)` with `.cost(now_ts: float, downloaded_gb: float) -> float` and `.hours(now_ts) -> float`
  - `within_cap(spend: Spend, now_ts: float, downloaded_gb: float, cap_usd: float = 2.00, cap_h: float = 2.5) -> bool`
  - `Manifest(path: str)` with `.env(**info)`, `.model(name, hf_repo, revision, path)` (records size + SHA256), `.image(shot_id, seed, prompt, workflow, file, scores: dict)`, `.decision(shot_id, owner_ok, note)`, `.done(shot_id, seed) -> bool`, `.save()` (JSON, atomic write)

- [ ] **Step 1: Write the failing tests**
```python
def test_cost_all_in():
    s = Spend(0.70, 0.20, 150, 5.0, start_ts=0)
    # 2 h GPU + 150 GB for 2 h at 0.20/GB/month (730 h) + 60 GB download at 5 $/TB
    assert abs(s.cost(7200, 60) - (1.40 + 150*0.20*2/730 + 0.30)) < 1e-6
def test_cap_hours_and_money():
    s = Spend(0.70, 0.20, 150, 5.0, 0)
    assert within_cap(s, 3600, 60) and not within_cap(s, 2.6*3600, 0) and not within_cap(Spend(1.5,0.2,150,5,0), 2*3600, 0)
def test_manifest_roundtrip_and_done(tmp_path): ...     # image() then done(id, seed) True; reload from disk keeps it
def test_model_records_sha256(tmp_path): ...             # small temp file, sha matches hashlib
```

- [ ] **Step 2: Run `pytest tests/test_manifest.py -v`** — Expected: FAIL.
- [ ] **Step 3: Implement** `bank/manifest.py` (stdlib only).
- [ ] **Step 4: Run the tests** — Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(bank): run manifest with model hashes, spend log and all-in cost cap"`

---

### Task 5: Validation runner, setup script and guide (CPU-tested with a fake ComfyUI)

**Files:**
- Create: `bank/run_validation.py`, `bank/setup_bank.sh`, `bank/README.md`
- Test: `tests/test_run_validation.py`

**Interfaces:**
- Consumes: Tasks 1-4.
- Produces CLI `python -m bank.run_validation <gate0a|download|gate0c|run|sheet|upload> --character mira --gpu-price X --storage-price Y --bw-price Z --start <unix ts>`:
  - `gate0a`: ComfyUI version >= 0.41; custom nodes installed (`ComfyUI-qwenmultiangle`, `ComfyUI-Impact-Pack`) and their git commits recorded; `/object_info` has every class_type in the three saved workflows; HF access to every model repo (no download); licences recorded from model cards; free disk >= 120 GB. Exit code 1 with the reason on any failure.
  - `download` (wraps `setup_bank.sh`, time-boxed 45 min): only files named by the saved workflows + Mira v2 LoRA + the 40 reference photos + onnx checkers; records each in the manifest with SHA256.
  - `gate0c`: every file present under the workflow's exact name; one throwaway run per workflow on a grey test image.
  - `run`: for shot 1-12 in order, both seeds, using `set_inputs` only; masters first; angles from #1, emotions from #3; checks after each image; ladder per design section 7 (second seed is already part; one FaceDetailer pass only where the ladder calls for it, saved as a separate file); checks `within_cap` before every submit; writes the manifest after every image.
  - `sheet`: one review sheet (both seeds per shot, face score, body result, flags) + `result.json` with `passes(...)` computed with `owner_ok=None` (pending).
  - `upload`: images, sheet, manifest, workflows to HF `yuvraj1205/mira-flux-lora/bank/mira/validation/`.

- [ ] **Step 1: Write the failing tests** (monkeypatch `bank.comfy.run` to copy a fixture PNG and count calls; checks patched to fixed scores)
```python
def test_run_makes_24_images_from_masters_only(tmp_path, fake_comfy): ...  # 12 shots x 2 seeds; angle inputs' LoadImage = shot 1 file; emotion = shot 3 file
def test_runner_stops_at_cap_and_writes_manifest(tmp_path, fake_comfy):   # clock past cap after 5 submits -> 5 calls, manifest saved, exit code 2
    ...
def test_resume_skips_done_images(tmp_path, fake_comfy): ...  # second run submits 0 jobs
def test_gate0a_reports_missing_node(fake_object_info): ...   # missing QwenMultiangleCameraNode -> exit 1, message names it
```

- [ ] **Step 2: Run `pytest tests/test_run_validation.py -v`** — Expected: FAIL.
- [ ] **Step 3: Implement** the runner and `setup_bank.sh` (HF downloads via `huggingface_hub.hf_hub_download`, `git clone` of the two custom nodes, `pip install rtmlib nudenet onnxruntime-gpu`). README: copy-paste steps for a fresh Vast instance for any character (`--character <name>`).
- [ ] **Step 4: Run all tests `pytest -q`** — Expected: all PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(bank): validation runner (gates, stages, ladder, cap, resume), setup script, guide"`

---

### Task 6: GPU session — the actual 12-image validation (owner rents the GPU)

**Files:**
- Modify: `bank/workflows/*.json` (saved at gate 0a), `docs/runs/2026-12-xx-validation.md` (run report, no images)

- [ ] **Step 1: Owner rents a host matching the Global Constraints; note its GPU, storage and bandwidth prices and the start time.**
- [ ] **Step 2: Save the official templates** (`templates-qwen_multiangle`, `image_qwen_image_edit_2511`, Z-Image Turbo official) from the ComfyUI template library into `bank/workflows/` in UI and API format; commit them before any edit. Expected: three pairs of JSON files, unmodified.
- [ ] **Step 3: `python -m bank.run_validation gate0a ...`** — Expected: exit 0, manifest lists ComfyUI version/commit, node commits, licences. On exit 1: stop, report, owner decides.
- [ ] **Step 4: `... download`** — Expected: finished within 45 min; every file with SHA256 in the manifest.
- [ ] **Step 5: `... gate0c`** — Expected: three throwaway outputs, exit 0.
- [ ] **Step 6: `... run`** — Expected: 24 images (+ any ladder files), manifest complete; exit 0, or exit 2 at the cap with everything saved.
- [ ] **Step 7: `... sheet` and `... upload`** — Expected: sheet + result.json on HF; spend so far printed.
- [ ] **Step 8: Owner reviews the sheet**; record decisions with `Manifest.decision`; recompute `passes(...)` with the owner's verdict; upload again.
- [ ] **Step 9: Write `docs/runs/<date>-validation.md`** (pass/fail per rule, spend, what failed and which ladder step was used) and update `STATUS.md`; commit and push. The full bank is NOT started in this plan.
