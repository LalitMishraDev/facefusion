# FaceFusion Performance & Quality Optimisation Requirements

**Target Branch / Scope:** Custom project branch (`test`) — FaceFusion `3.9.2`  
**Primary Use Case:** Single-pipeline video face swap (`face_swapper`) where **both source and target are fixed**  
**Document Purpose:** Define clear functional, visual-quality, architectural, and measurable performance requirements to drastically reduce video face-swap processing time while fixing stability, texture, skin-tone, and facial-proportion defects.

---

## 1. Problem Statement

### 1.1 Performance Bottleneck
Currently, running a face swap on a **15-minute, 360p video (< 100 MB)** using the **lowest available quality settings** takes **30+ hours** to complete.

For a ~15-minute video (~22,500–27,000 frames at 25–30 fps), 30+ hours corresponds to roughly **4–5+ seconds per frame** (or **~0.2–0.25 FPS**), which makes iterative testing and production runs impractical.

### 1.2 Visual Quality & Stability Defects (Observed at Lowest Settings)
Alongside slow speed, the current output exhibits four recurring visual issues:

1. **Wobbly / Unstable Face (~60% of the time):**
   - The swapped face visibly jitters, shifts, or wobbles across frames roughly **60% of the time**, breaking temporal stability.
2. **Cartoonish / Synthetic Appearance (~10% of the time):**
   - Roughly **10% of the time**, the swapped face looks flat, over-smoothed, or cartoonish rather than photorealistic.
3. **Skin Tone Mismatch:**
   - The swapped face skin color and lighting do not match the surrounding target face, forehead, or neck skin.
4. **Facial Feature & Face Size Distortion:**
   - The target's **eyes, nose, lips sizes, and overall face size/proportions** shift toward the source face's geometry instead of keeping the target's natural anatomy.

### 1.3 Project-Specific Constraint (Key Opportunity)
Unlike general-purpose FaceFusion usage where arbitrary unknown sources and targets are supplied on every run:
1. **The Source is fixed** (same source face image / identity across the pipeline).
2. **The Target is fixed** (known, unchanging target video / recurring target subject).

Because both inputs are fixed, general-purpose per-frame discovery, re-verification, and repeated I/O overhead can be bypassed, precomputed, cached, or replaced with custom project-specific logic—while also applying targeted stabilization, color matching, and proportion-preserving fixes tuned to this fixed source/target pair.

---

## 2. How FaceFusion Face Swap Currently Works

![FaceFusion Current Face-Swap Pipeline & Bottleneck Map](./face_swap_current_flow.svg)

See the full breakdown and section-by-section diagrams in [FACE_SWAP_CURRENT_FLOW.md](./FACE_SWAP_CURRENT_FLOW.md):
- **End-to-End Video Pipeline:** [end_to_end_pipeline_flow.svg](./end_to_end_pipeline_flow.svg) (`facefusion.py` → `image_to_video.py` → `to_video.py` → `restore_audio` → `finalize_video`)
- **Per-Frame `face_swapper` & ONNX Flow:** [per_frame_swap_flow.svg](./per_frame_swap_flow.svg) (`process_temp_frame` → `extract_source_face` & `select_faces` → `warp_face_by_face_landmark_5` → `implode_pixel_boost` → `forward_swap_face` → `paste_back`)

---

## 3. Root Causes in Current Codebase

### 3.1 Speed & Throughput Bottlenecks
1. **Redundant Per-Frame Wrapper & Source Processing (`workflows/core.py`, `face_swapper/core.py`)**
   - `process_temp_frame()` reads `source_vision_frames`, fetches `reference_vision_frame`, extracts masks, and checks audio/voice frames on **every frame**.
   - `process_frame()` calls `extract_source_face(source_vision_frames)` on **every frame**.
   - `forward_swap_face()` recomputes `prepare_source_embedding(source_face)` (or `prepare_source_frame(...)`), `convert_source_embedding()` / `get_static_model_initializer()` dot products, and `balance_source_embedding()` on every frame/tile even though the source never changes.
2. **Redundant Per-Frame Target Analysis (`face_selector.py`, `face_detector.py`, `face_landmarker.py`, `face_recognizer.py`, `face_classifier.py`)**
   - Every frame independently runs face detection, 5/68 landmark extraction, embedding recognition, and selector matching via `select_faces()`, without reusing a pre-indexed target manifest across runs.
3. **Inference Serialization & Execution Overhead (`inference_manager.py`, `execution.py`, `thread_helper.py`, `program.py`)**
   - ONNX inference calls are gated by `conditional_thread_semaphore()`, limiting true parallel execution.
   - Default `--video-memory-strategy` is `strict`, and suboptimal/CPU execution provider fallback dominates per-frame latency.
4. **Disk Frame I/O & Pre-Analysis Overhead (`to_video.py`, `content_analyser.py`)**
   - `workflow_strategy == 'disk'` writes and reads ~22,500–27,000 image files on disk before re-encoding.
   - `analyse_video()` scans the target video before processing on every run, even when the fixed target is already verified.

### 3.2 Visual Quality & Stability Root Causes
1. **Why Face Looks Wobbly (~60% Unstable)**
   - `face_tracker_score` defaults to `0.0` (`program.py`, `face_selector.py`), so `track_faces()` is skipped and each frame runs independent `get_static_faces()`.
   - `estimate_matrix_by_face_landmark_5()` (`face_helper.py`) fits `cv2.estimateAffinePartial2D(..., method=cv2.RANSAC, ransacReprojThreshold=100)` using **only 5 unsmoothed landmarks per frame**. On compressed 360p video, small frame-to-frame landmark jitter directly causes the warped crop and paste-back region to wobble constantly.
2. **Why Face Looks Cartoonish (~10% of the Time)**
   - At lowest settings (`face_swapper_pixel_boost` at native 128/256, no `face_enhancer`, no `expression_restorer`), `forward_swap_face()` outputs a synthetic low-resolution crop (`normalize_crop_frame()`). When target frames have motion blur, side angles, shadows, or 360p compression artifacts, the neural swapper produces over-smoothed, plasticky, or cartoonish skin/feature textures.
3. **Why Skin Tone Does Not Match**
   - `paste_back()` (`face_helper.py`) performs a raw linear alpha blend:
     `paste_vision_frame = paste_vision_frame * (1 - inverse_vision_mask) + inverse_vision_frame * inverse_vision_mask`
   - There is **no color correction, LAB/mean-std color transfer, histogram matching, or lighting/exposure adaptation** between the swapped crop and the target frame's skin.
4. **Why Eyes, Nose, Lips & Face Size Shift Toward Source**
   - The swapper model generates the interior face from the source identity embedding (`prepare_source_embedding` / `balance_source_embedding` controlled by `face_swapper_weight`), which transfers source eye/nose/lip proportions into the output crop.
   - `warp_face_by_face_landmark_5()` only applies a 5-point similarity transform (uniform scale, rotation, translation) to a fixed `WARP_TEMPLATE_SET` (`arcface_128`, `ffhq_512`, etc.), and `paste_back()` overwrites the masked target region without warping or constraining eye/nose/lip geometry back to the target's 68-point facial anatomy.

---

## 4. Optimisation Objectives & Targets

| Metric | Current Baseline | Target Requirement |
|--------|------------------|--------------------|
| **Input Video** | 15 min, 360p, < 100 MB | Same (15 min, 360p, < 100 MB) |
| **Total Wall-Clock Time** | **30+ hours** | **< 1 hour** (first milestone); **< 15–30 minutes** stretch target (**>= 15–30+ FPS** depending on hardware) |
| **Face Stability** | Wobbly ~60% of the time | Smooth, temporally stable tracking/alignment with minimal landmark jitter |
| **Texture Realism** | Cartoonish ~10% of the time | Natural texture consistency without plasticky/cartoon artifacts |
| **Skin & Lighting Match** | Noticeable skin tone mismatch | Matched skin tone, contrast, and color temperature against target face |
| **Facial Proportions** | Eyes/nose/lips/face size shifted toward source | Preserve target's eye, nose, lip sizes and overall face proportions while transferring source identity |

---

## 5. Target Optimised Pipeline Overview & Functional Requirements

![Target Optimised Pipeline — Fixed Source + Fixed Target Architecture](./optimised_target_flow.svg)

```mermaid
flowchart TD
    classDef cache fill:#ECFDF5,stroke:#059669,color:#065F46,stroke-width:2px
    classDef stream fill:#EFF6FF,stroke:#3B82F6,color:#1E3A8A,stroke-width:1.5px
    classDef quality fill:#F5F3FF,stroke:#7C3AED,color:#5B21B6,stroke-width:2px

    subgraph Precompute["1. One-Time Precomputation & Bypass (Runs Once)"]
        P1["FR-1: Cache fixed source_face & embedding"]:::cache
        P2["FR-2 & FR-7: Build/load smoothed target face manifest"]:::cache
        P3["FR-3 & FR-5: Skip analyse_video + keep models resident (tolerant)"]:::cache
        P1 --> P2 --> P3
    end

    subgraph Stream["2. Fast Memory Stream & Accelerated Swap"]
        S1["FR-4: Bounded in-memory 360p stream (no disk PNGs)"]:::stream
        S2["FR-7 & FR-10: Smoothed landmarks + 68-pt proportion calibration"]:::quality
        S3["FR-5: CoreML/CUDA EP + relaxed semaphore / batched ONNX"]:::cache
        S1 --> S2 --> S3
    end

    subgraph Quality["3. Visual Defect Fixes Before Blend"]
        Q1["FR-8: High-freq skin detail transfer (fix 10% cartoonish)"]:::quality
        Q2["FR-9: Fast LAB/luminance match in paste_back (fix skin mismatch)"]:::quality
        Q3["FR-7 & FR-10: Tuned feathered mask blend"]:::quality
        Q1 --> Q2 --> Q3
    end

    subgraph Out["4. Output & Validation"]
        O1["FR-4.2: Hardware FFmpeg encode + audio stream copy"]:::cache
        O2["FR-6: 30-60s slice benchmark & chunked 15-min run"]:::stream
        O1 --> O2
    end

    P3 --> S1
    S3 --> Q1
    Q3 --> O1
```

### 5.1 Performance & Pipeline Requirements

#### FR-1: Fixed-Source Precomputation & Caching
- **FR-1.1:** Extract `source_face` (detection, landmarks, embedding) **once** during initialization/pre-processing rather than inside `process_frame()`.
- **FR-1.2:** Precompute and cache the model-specific source tensor/embedding (`prepare_source_embedding` / `convert_source_embedding` / `prepare_source_frame`) once per run (or persist to disk cache for the fixed source).
- **FR-1.3:** Avoid repeating static source frame reads (`read_static_images(source_paths)`) on every frame in `workflows/core.py`.

#### FR-2: Fixed-Target Pre-Analysis, Caching & Reuse
- **FR-2.1:** Support a **precomputed target face cache/manifest** (keyed by frame number) storing bounding boxes, landmarks (`5/68`, `68`), and selected target face metadata so repeated runs on the fixed target skip `face_detector`, `face_landmarker`, and `face_recognizer` completely.
- **FR-2.2:** Support **interval-based detection + lightweight tracking/interpolation** (e.g., run `face_detector` every *N* frames and propagate/refine across intermediate frames) for generating the initial target cache faster.
- **FR-2.3:** Restrict target face selection to the known target subject without running unnecessary `face_classifier` attribute inference per frame.

#### FR-3: Customised Fast Execution Mode / Pipeline Bypass
- **FR-3.1:** Provide a dedicated custom project mode / configuration (CLI preset, `facefusion.ini` profile, or custom workflow module on `test`) tailored for the fixed-source + fixed-target workflow.
- **FR-3.2:** Skip redundant per-run `analyse_video()` scanning and unused audio/voice frame checks (`conditional_get_source_audio_frame` / `conditional_get_source_voice_frame`) when running `face_swapper` alone on already-verified fixed inputs.
- **FR-3.3:** Keep standard FaceFusion behavior intact or cleanly gated behind project configuration.

#### FR-4: Memory, I/O & FFmpeg Pipeline Optimisation
- **FR-4.1:** Prefer bounded-queue in-memory frame streaming (`workflow_strategy == 'memory'` or producer-consumer pipeline) to eliminate writing/reading ~25,000 temporary PNG/image files on disk.
- **FR-4.2:** Optimize FFmpeg decode/encode parameters (hardware acceleration such as `videotoolbox` on macOS or NVENC on NVIDIA, fast encode presets, direct audio stream copy in `restore_audio()`).
- **FR-4.3:** Avoid redundant frame resizing and color-space conversions when source/temp/output resolutions already match 360p.

#### FR-5: Inference & Compute Acceleration
- **FR-5.1:** Benchmark and enforce the fastest available ONNX Runtime execution provider on the target machine (`coreml`, `cuda`, `tensorrt`, etc.) and warn clearly if falling back to `cpu`.
- **FR-5.2:** Audit and relax `conditional_thread_semaphore()` contention where safe, or introduce **batched ONNX inference** across frames where model input shapes permit.
- **FR-5.3:** Keep ONNX sessions resident in memory (`video_memory_strategy = 'tolerant'`) to avoid mid-run model reloads.

#### FR-6: Resumability, Observability & Benchmarking
- **FR-6.1:** Add stage-level timing instrumentation (decode, detection/landmarks, swap inference, post-process/color-match, FFmpeg encode) to report exact per-stage bottlenecks.
- **FR-6.2:** Provide a repeatable short-slice benchmark command (`--trim-frame-start` / `--trim-frame-end` on a 30–60s clip) to validate FPS and visual fixes before full 15-minute runs.
- **FR-6.3:** Support chunked processing / checkpointing so 15-minute jobs can resume or run in parallel segments.

---

### 5.2 Visual Quality, Stability & Proportion Requirements

#### FR-7: Temporal Stabilization (Fix 60% Wobbly / Unstable Face)
- **FR-7.1:** Enable and tune temporal face tracking (`face_tracker_score > 0`) and add **temporal smoothing** (Exponential Moving Average / One-Euro / Kalman filter) across frames for:
  - Bounding boxes
  - `5/68` and `68` facial landmarks
  - Derived affine transform matrices (`estimate_matrix_by_face_landmark_5`)
- **FR-7.2:** Smoothly interpolate or reject single-frame landmark outliers (e.g., sudden scale/angle spikes caused by 360p blur or compression) before calling `cv2.warpAffine()`.
- **FR-7.3:** Optionally apply light temporal blending on the swapped crop or mask boundary across adjacent frames to eliminate frame-to-frame micro-flicker.

#### FR-8: Reduce Cartoonish / Over-Smoothed Artifacts (Fix 10% Cartoonish Frames)
- **FR-8.1:** Evaluate and select the best speed-vs-realism `face_swapper` model for the fixed source/target pair (avoid models/settings that produce waxy or flat textures on 360p crops).
- **FR-8.2:** Add a **lightweight, fast detail/grain restoration pass** (e.g., transferring high-frequency skin texture/noise or mild unsharp/Laplacian detail from the original target face crop back onto the swapped crop) so skin does not look plastic or cartoonish—without incurring the heavy latency of a full neural `face_enhancer`.
- **FR-8.3:** Handle low-confidence / extreme-pose / motion-blurred frames cleanly (e.g., blend weight attenuation or fallback smoothing) so degraded frames do not produce sudden cartoonish artifacts.

#### FR-9: Skin Tone & Lighting Matching (Fix Skin Color Mismatch)
- **FR-9.1:** Add **fast color & tone transfer** inside `swap_face()` / `paste_back()` (e.g., LAB mean/std color transfer or masked skin-region histogram/luminance matching between `crop_vision_frame` and the target face crop) before alpha blending.
- **FR-9.2:** Tune mask feathering (`face_mask_blur`, `face_mask_padding`, and masked area/region blending) so transitions across cheeks, forehead, and jawline are seamless under varying target lighting.

#### FR-10: Preserve Target Facial Geometry & Proportions (Fix Eyes, Nose, Lips & Face Size Shift)
- **FR-10.1:** Calibrate `face_swapper_weight` and embedding blending (`balance_source_embedding`) for the fixed source/target pair so identity transfers cleanly without distorting the target's eye size, nose size/width, lip thickness, or overall face scale.
- **FR-10.2:** Evaluate swapper model variants and warping/masking strategies (`face_mask_areas` / `face_mask_regions` or 68-landmark piecewise/TPS alignment or lightweight expression/geometry preservation) to anchor eyes, nose, and mouth positions/sizes to the **target's** 68-point facial landmarks rather than letting source proportions override the target face shape.
- **FR-10.3:** Validate on challenging frames (wide eyes, smiling, side profile, close-up) of the fixed target video that target facial proportions remain consistent.

---

## 6. Non-Functional Requirements

1. **Hardware Compatibility:** Explicitly document and tune for the host execution environment (e.g., macOS Apple Silicon CoreML vs CUDA GPU vs CPU) so acceleration settings are deterministic and reproducible.
2. **Audio & Timing Integrity:** Output video must preserve exact frame rate, total frame count, duration, and audio synchronization.
3. **Configurability:** Custom speed + quality settings must be reproducible via a single documented CLI command or INI config profile.
4. **Maintainability:** Customisations must remain cleanly isolated on the `test` branch (or behind explicit project flags/modules) relative to upstream `master`.

---

## 7. Recommended Implementation Phases

1. **Phase 1 — Profile & Visual Diagnosis on a 30–60s Slice**
   - Instrument stage timings on a short segment of the 360p target video.
   - Verify active `execution_providers`, `workflow_strategy`, `video_memory_strategy`, and baseline swapper model settings.
   - Capture sample frames showing the wobbly, cartoonish, skin-mismatch, and proportion-shift defects for before/after comparison.
2. **Phase 2 — Fixed-Source & Fixed-Target Caching + Speed Wins**
   - Precompute/cache fixed source face & embeddings once.
   - Build fixed-target face/landmark cache (with temporal smoothing applied offline/during cache generation!).
   - Bypass redundant `analyse_video()` and per-frame source/audio work; switch to optimized memory streaming + fast FFmpeg encode.
3. **Phase 3 — Visual Quality Fixes (Stability, Skin Match, Proportions, Texture)**
   - Add landmark/affine temporal smoothing (`FR-7`).
   - Add fast LAB/histogram skin color matching in `paste_back()` (`FR-9`).
   - Tune `face_swapper_weight`, model choice, masking, and lightweight detail preservation (`FR-8`, `FR-10`).
4. **Phase 4 — Full 15-Minute Validation**
   - Run end-to-end on the full 15-minute 360p video, verify wall-clock runtime against target SLA, and inspect output for stability, realism, skin match, facial proportions, and audio sync.
