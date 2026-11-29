# Fixed-Pair Pipeline — Implemented Results & Experimental Approaches

**Branch:** `release/test-Optimisation` (FaceFusion `3.9.2` upstream code kept untouched; custom pipeline lives in `project_specific/`)  
**Hardware:** MacBook Pro, Apple M1 (4P + 4E CPU, 8-core GPU + 16-core ANE, 16 GB unified memory), macOS, ONNX Runtime `1.31.0`  
**Target Video:** `640×360`, `29.97 fps` (`30000/1001`), `947.2 s` (`15m 47s`), `28,388` frames, AAC audio (`49 MB`)  
**Related Specs:** [OPTIMISATION_REQUIREMENTS.md](./OPTIMISATION_REQUIREMENTS.md) · [PROJECT_FIXED_PIPELINE.md](./PROJECT_FIXED_PIPELINE.md)

---

## 1. Visual Architecture & Measured Timings

![Fixed-Pair Apple M1 CoreML Pipeline — Implemented Architecture & Measured Timings](./fixed_pair_pipeline_flow.svg)

```mermaid
flowchart TD
    classDef cache fill:#ECFDF5,stroke:#059669,color:#065F46,stroke-width:2px
    classDef stream fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A,stroke-width:1.5px
    classDef swap fill:#F5F3FF,stroke:#7C3AED,color:#5B21B6,stroke-width:2px
    classDef warn fill:#FFFBEB,stroke:#D97706,color:#92400E,stroke-width:1.5px

    subgraph Pre["1. One-Time Precompute (Cached in data/cache/)"]
        A1["A1 Identity Pack (1.6 s)<br/>source_face.npz (628x855) + reference_face.npz"]:::cache
        A2["A2 Presence Scan (14.4 min @ 32.8 fps)<br/>28,388 frames -> reference_frames.jsonl"]:::cache
        A3["A3 Shot List & Contact Sheet (7.2 s)<br/>14,703 included (51.8%, 145 ranges) / 13,685 skipped"]:::cache
        A4["A4 Geometry Pack (8.0 min @ 30.5 fps)<br/>Cut-split + zero-phase One-Euro -> geometry_pack.npz"]:::cache
        A1 --> A2 --> A3 --> A4
    end

    subgraph Run["2. Step C Single-Pass VideoToolbox Encode (30.7 min total)"]
        D["VideoToolbox Decode (640x360 BGR24, queue=12)"]:::stream
        G{"Frame in<br/>geometry_pack?"}:::warn
        S1["CoreML MLProgram+ALL (ANE+GPU)<br/>hyperswap_1a_256 (68.7 ms) + xseg_1 & 68-pt hull (48.8 ms)"]:::swap
        S2["Split LAB (L=0.65, ab=0.30) + paste_back (3.4 ms)"]:::swap
        P["Passthrough original frame unchanged (~0 ms swap)"]:::stream
        E["h264_videotoolbox (1800k) + 4x chunk concat + AAC copy"]:::cache
        D --> G
        G -- "Yes (14,703)" --> S1 --> S2 --> E
        G -- "No (13,685)" --> P --> E
    end

    A4 --> D
```

---

## 2. Headline Performance Results (30+ Hours → 30.7 Minutes)

### 2.1 CoreML Apple Neural Engine (`MLProgram + ALL`) Discovery
FaceFusion `3.9.2` defaults macOS CoreML to `MLComputeUnits: CPUAndGPU` ([face_swapper/core.py](../../facefusion/processors/modules/face_swapper/core.py)), leaving the Apple M1 Neural Engine unused. Enabling `MLComputeUnits: ALL` nearly doubled throughput and revealed that `hyperswap_1a_256` (`256×256`, 4× pixel resolution) runs **faster** than `inswapper_128_fp16` (`128×128`) on M1:

| Model / Provider Mode | Crop Size | Measured Latency | Throughput | Notes |
|-----------------------|-----------|------------------|------------|-------|
| `inswapper_128_fp16` — `CPUExecutionProvider` (4T) | 128×128 | 1,207.6 ms | 0.83 fps | CPU fallback baseline |
| `inswapper_128_fp16` — `CoreML NeuralNetwork ALL` | 128×128 | 1,178.1 ms | 0.85 fps | Only 34/273 nodes supported |
| `inswapper_128_fp16` — `CoreML MLProgram CPUAndGPU` (FF default) | 128×128 | 137.0 ms | 7.30 fps | GPU-only default |
| `inswapper_128_fp16` — `CoreML MLProgram ALL` (GPU + ANE) | 128×128 | 74.9 ms | 13.36 fps | 1.8× faster than FF default |
| **`hyperswap_1a_256` — `CoreML MLProgram ALL` (GPU + ANE)** | **256×256** | **68.0 ms** | **14.70 fps** | **Selected: 4× resolution & faster** |

### 2.2 Presence Breakdown (All `28,388` Frames)
Measured via [analyse_reference_frames.py](../../project_specific/analyse_reference_frames.py):

| Distance Threshold | Raw Matched Frames | Bridged (`gap <= 8`, `±2`) | Share of 28,388 | Skipped Passthrough | Bridged Ranges |
|--------------------|--------------------|----------------------------|-----------------|---------------------|----------------|
| **`0.30`** (used) | 13,023 (45.9%) | **14,703** | **51.8%** | **13,685 (48.2%)** | 145 |
| `0.35` | 16,366 (57.7%) | 17,550 | 61.8% | 10,838 (38.2%) | 106 |
| `0.40` | 18,034 (63.5%) | 19,009 | 67.0% | 9,379 (33.0%) | 87 |

### 2.3 Complete 15m 47s Run Breakdown (`final_swapped.mp4`)

| Stage | Wall Time | Measured Speed |
|-------|-----------|----------------|
| **One-time A1 Identity Pack** | 1.6 s | `source` `628×855`, `reference` `639×762` |
| **One-time A2 Presence Scan** (28,388 frames) | 14.4 min | 32.8 fps |
| **One-time A3 Shot List & Contact Sheet** | 7.2 s | 145 ranges |
| **One-time A4 Smoothed Geometry Pack** (14,703 frames) | 8.0 min | 30.5 fps |
| **Step C Full Encode (28,388 frames, 4 chunks + AAC copy)** | **30.7 min** (`1,844.5 s`) | **15.4 fps overall** / **8.0 fps swapped** |
| **Output (`data/output/final_swapped.mp4`)** | `212 MB` | `640×360`, `29.97 fps`, `28,387` video frames, `40,793` bit-identical AAC audio frames |

*(Note: Initial `inswapper_128_fp16` 30-second slice ran at 6.57 fps = 37.8 min projected, but left skin tone and facial detail too close to the target actor due to 128×128 resolution, 0.85 full-LAB color match, and 0.25 target high-frequency detail copy. Upgrading to `hyperswap_1a_256` with split LAB `L=0.65 / ab=0.30` and `detail=0.0` solved those issues and cut runtime to 30.7 min.)*

---

## 3. All Three Approaches Evaluated & Decision Record

After completing the full 15m 47s encode (**v1**), we ran two targeted 15-second experiments (**v2** and **v3**) on the hardest two-person kissing / high-yaw section (`frames 14763..15212`) to see if the remaining ~10% edge-case defects could be eliminated. Both experiments introduced or retained trade-offs, so **Approach 1 (v1)** was locked and committed as the canonical pipeline matching `data/output/final_swapped.mp4`.

| Dimension | **Approach 1 — v1 (SELECTED & COMMITTED)** | **Approach 2 — v2 (Rejected)** | **Approach 3 — v3 (Rejected)** |
|-----------|---------------------------------------------|--------------------------------|--------------------------------|
| **Swapper & Weight** | `hyperswap_1a_256`, `weight=0.65` | `hyperswap_1a_256`, `weight=0.65` | `hyperswap_1a_256`, `weight=0.65` |
| **Masking** | `box (blur=0.25)` + dilated `68-pt hull` + **`xseg_1`** | `box (blur=0.25)` + dilated `68-pt hull` (**no `xseg_1`**) | `box (blur=0.35)` + **`xseg_1`** (no 68-pt hull) + `<25%` occlusion skip |
| **Color / Detail** | Split LAB (`L=0.65`, `ab=0.30`), `detail=0.0` | Split LAB (`L=0.65`, `ab=0.30`), `detail=0.0` | Split LAB (`L=0.65`, `ab=0.30`), `detail=0.0` |
| **Pose Attenuation** | `yaw > 0.65` → `0.70`, `score < 0.40` → `0.75` | Removed (`1.0` always) | Removed (`1.0` always) |
| **Tracking / Smoothing** | Zero-phase One-Euro (`min_cutoff=1.2`, `beta=0.02`), `lm_score > 0.50` | One-Euro (`1.0`, `beta=0.08`), `lm_score >= 0.35`, pre-cut spike rejection | One-Euro (`1.2`, `beta=0.02`), `lm_score > 0.50`, pre-cut spike rejection |
| **Measured Compute** | **~121 ms/frame** (**8.0 fps** swapped / **30.7 min** full encode) | **72.5 ms/frame** (**13.8 fps** swapped / ~18 min proj.) | **117.1 ms/frame** (**8.5 fps** compute / ~30 min proj.) |
| **Observed Visual Quality** | **Best overall:** ~90% stable, natural texture (not cartoonish), strong identity & skin match, clean separation on two-person scenes. Residual ~10% wobble/ghosting/eye artifacts on extreme angles or close overlap. | **Worse:** Removing `xseg_1` caused the dilated hull to merge/dilute both faces when two actors kissed; `beta=0.08` + `lm_score >= 0.35` increased face instability. | **No meaningful improvement:** Kept the same overlap/kissing distortion issues on `14763..15212` as v1/v2 while adding complexity. |
| **Decision** | **Keep & commit as canonical pipeline** (matches `final_swapped.mp4`). | Discard. | Discard. |

### Key Takeaways for Any Future Work
- **`xseg_1` is mandatory on two-person / kissing scenes:** Dropping `xseg_1` saves ~48 ms/frame (~12 min on full encode), but causes immediate face merging whenever two faces touch or overlap.
- **Tight One-Euro (`min_cutoff=1.2, beta=0.02`) + `lm_score > 0.50`** gives the best stability on 360p H.264 footage; loosening either parameter immediately reintroduces jitter.
- **Residual ~10% hard frames** (extreme side profiles > 70°, heavy kissing overlap on low-res 360p footage) are a fundamental limit of 5-point affine 2D face swappers on compressed 360p video rather than a quick masking tweak.

---

## 4. Pipeline Script Layout & Usage

All custom code is isolated under `project_specific/` (standard FaceFusion modules are unmodified):

```text
project_specific/
├── analyse_reference_frames.py      # Full-video presence scan -> data/analysis/reference_frames.jsonl
├── fixed_pipeline.py                # CLI: prepare-shotlist | prepare-geometry | preview | slice | run
└── fixed_pipeline/
    ├── config.py                    # Locked M1 v1 defaults (hyperswap_1a_256, CoreML ALL, VideoToolbox)
    ├── identity.py                  # Step A1: source_face.npz, reference_face.npz, balanced embedding
    ├── shot_list.py                 # Step A3: shot_list.json + presence_contact.jpg
    ├── geometry.py                  # Step A4: cut-split + spike rejection + zero-phase One-Euro -> geometry_pack.npz
    ├── engine.py                    # CoreML MLProgram+ALL swapper + xseg_1 + 68-pt hull + split LAB + paste_back
    ├── preview.py                   # Step B: 24-pair preview sheet + weight calibration + HTML viewer
    └── runner.py                    # Step C: bounded-queue VideoToolbox encode + 7,500-frame checkpoints + AAC copy
```

### Reproducible Commands (v1 Pipeline)
```bash
# 1. Presence scan (once per target video)
OMP_NUM_THREADS=1 venv/bin/python project_specific/analyse_reference_frames.py

# 2. Identity pack + shot list + contact sheet
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py prepare-shotlist --threshold 0.30

# 3. Preview gate (24 pairs + weight sheet + HTML) & 30s validation slice
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py preview
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py slice --seconds 30

# 4. Build smoothed geometry pack (once) & run full 28,388-frame encode (~30.7 min)
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py prepare-geometry --threshold 0.30
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py run -o data/output/final_swapped.mp4
```
