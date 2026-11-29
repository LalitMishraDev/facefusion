# Fixed-Pair Project Pipeline

**Scope:** This project only. Source, target, and reference stay the files in `data/`.  
**Machine this plan is locked to:** MacBook Pro, Apple M1 (4 performance + 4 efficiency cores, 8-core GPU), 16 GB unified memory, macOS, ONNX Runtime 1.31 with `CoreMLExecutionProvider` and `CPUExecutionProvider`.  
**Subject:** One woman. Selection is by face identity against `data/reference`, not by “any face in frame”.

This document turns [OPTIMISATION_REQUIREMENTS.md](./OPTIMISATION_REQUIREMENTS.md) into a single custom run path. Standard FaceFusion stays unchanged. The custom path is a separate precompute step plus a thin swap step that reads the precompute cache.

---

## 1. What is already fixed

| Role | Path | What it is |
|------|------|------------|
| Source identity | `data/source/WhatsApp Image 2026-11-27 at 19.01.16.jpeg` | One still, 722×1599. The face to transfer. |
| Reference identity | `data/reference/Screenshot 2026-11-29 at 7.10.00 PM.png` | One still, 1420×1112. The face that must be present before a frame is swapped. |
| Target | `data/target/*.mp4` | H.264 640×360, AAC audio, 29.97 fps (`30000/1001`), **28,388 frames**, duration **947.2 s (15 min 47 s)**, 49 MB. |

Nothing in those three inputs changes between runs. Detection, identity comparison, landmark smoothing, and the source embedding are therefore a one-time job. A later run only re-reads the cache.

There is one source photo. That is enough to build one identity embedding. It is not enough to train a new swap network. Training a custom model would take longer than many full runs and would look worse than the existing swapper. The “model prepared beforehand” in this plan is an **identity-and-geometry pack**, not a newly trained network.

---

## 2. What the application should stop doing

On a normal FaceFusion frame the code detects, landmarks, recognizes, selects, warps, swaps, and blends, and it repeats the source read every frame. For this pair that work splits in two:

| Work | When | Runs on frames where she is absent |
|------|------|-------------------------------------|
| Read source image, detect source face, build embedding | Once | No |
| Read reference image, build reference embedding | Once | No |
| Detect + compare target frames, write presence list | Once, cached | Yes, but cheap and never repeated |
| 5-point and 68-point landmarks, smooth them, store the warp | Once per present frame, cached | No |
| Swapper ONNX forward, color match, detail restore, paste | Every approved present frame | No |
| `analyse_video()`, voice/audio frame checks, face enhancer, expression restorer | Never in this project | No |
| Disk PNG per frame | Never | No |

Absent frames are copied from the decoded original into the same encoder. They are not “processed” and they are not left out of the file. Dropping them would change duration and desync audio. The time saving is skipping detection and the swap network, not skipping the frame in the output.

---

## 3. Approach

```mermaid
flowchart TD
    classDef once fill:#ECFDF5,stroke:#059669,color:#065F46
    classDef gate fill:#FFFBEB,stroke:#D97706,color:#78350F
    classDef run fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A

    subgraph Once["A. Once, before any full swap"]
        A1["A1 Identity pack<br/>source embedding + reference embedding"]:::once
        A2["A2 Presence scan<br/>every target frame vs reference"]:::once
        A3["A3 Shot list<br/>timestamp, include or skip, score"]:::once
        A4["You check the contact sheet<br/>wrong person, missed face, bad cut"]:::gate
        A5["A4 Geometry pack<br/>smooth 5/68 points only on included frames"]:::once
        A1 --> A2 --> A3 --> A4 --> A5
    end

    subgraph Proof["B. Proof, a few frames only"]
        B1["Swap the sample frames in the sheet"]:::run
        B2["You accept or reject preview"]:::gate
        B1 --> B2
    end

    subgraph Full["C. Full encode, one pass"]
        C1["Decode 640x360 with VideoToolbox"]:::run
        C2{"Frame in shot list?"}:::run
        C3["Warp with cached matrix, swap, match color, paste"]:::run
        C4["Write the original frame unchanged"]:::run
        C5["One H.264 VideoToolbox file + copied AAC"]:::run
        C1 --> C2
        C2 -->|yes| C3 --> C5
        C2 -->|no| C4 --> C5
    end

    A5 --> B1
    B2 -->|accepted| C1
    B2 -->|rejected| A3
```

### A1 — Identity pack (seconds)

Run face detection once on the source photo and once on the reference screenshot.

Store under `data/cache/`:

- `source_face.npz` — crop, 5-point landmarks, ArcFace embedding, the tensor `prepare_source_embedding` would have rebuilt every frame.
- `reference_face.npz` — embedding only. This is the lock for “is she in this frame?”.
- A short `identity.json` with image paths and file hashes. If either image file changes, the pack is stale and must be rebuilt.

The source photo is a tall phone image. The pack step must record the face box size. If the detected face is small inside that 722×1599 frame, later cartoonish texture is limited by the photo, and no swapper setting will invent detail that was never there.

### A2 — Presence scan (minutes, once)

Decode the target with VideoToolbox. Do not write PNGs.

For each frame:

1. Detect faces with `yolo_face` at 360p. The frame is already 640×360, so do not resize it.
2. Embed each detected face and compare to `reference_face.npz` with the same distance FaceFusion uses in reference mode.
3. Keep the closest face. Record `frame_index`, `time_sec` (`frame_index / (30000/1001)`), distance, score, box, and 5-point landmarks.

Detection stride: **every frame** on this file. 28,388 frames at 360p is small, and cuts in an intro are short. Skipping frames during the scan is what creates missed entrances. The scan is still far cheaper than a swap, because it never loads the swapper.

### A3 — Shot list

Turn per-frame distances into ranges.

Rules:

- **Include** when distance ≤ `0.30` (stricter than a loose match, so a different woman in frame is left alone).
- **Bridge** a gap of 8 frames or fewer (about 0.27 s) between two includes. Those gaps are blinks, motion blur, or a detector miss, and leaving them original makes the face pop.
- **Exclude** everything else, including long stretches with no face and frames where a different face wins.
- **Expand** each included range by 2 frames on each side so the blend does not start on the exact frame the detector became confident.
- Split a range when the box jumps by more than ~25% of face width in one frame. That is a cut, not a track. Smooth inside a range, never across a cut.

Write `data/cache/shot_list.json`:

```json
{
  "fps": "30000/1001",
  "frame_count": 28388,
  "duration_sec": 947.21,
  "ranges": [
    {"start": 120, "end": 480, "start_sec": 4.004, "end_sec": 16.016, "reason": "reference"}
  ]
}
```

Also write `data/cache/presence_contact.jpg`: a grid of the first, middle, and last frame of every range, plus a grid of excluded frames taken every 10 seconds. This is the first thing you look at. No swap has happened yet.

### A4 — Geometry pack (only included frames)

For each included frame, compute 68-point landmarks and the 5-point affine (`estimate_matrix_by_face_landmark_5`). Then smooth **inside each range only**:

- One-Euro or EMA on the 5 points, the 68 points, and the box.
- Reject a single-frame scale or angle spike before smoothing, using the previous and next frame in the same range.

Store `data/cache/geometry/<frame_index>.npz` with the smoothed 5 points, 68 points, 2×3 matrix, and a feathered mask. The full run must not call the detector, landmarker, or recognizer again.

### B — Preview gate (the only UI you need)

Do not use the full Gradio workspace to babysit the 15-minute job. Add one project preview page that:

1. Shows the contact sheet from A3 (included vs excluded, with timestamp).
2. Swaps **only the sample frames** (about 20–40): first, middle, and last of the longest ranges, the worst distance still included, and the largest yaw in the geometry pack.
3. Shows original | swapped side by side.
4. Gives two actions: **accept shot list** and **reject**. Reject returns you to the distance threshold or to a hand-edited range. It does not start the full encode.

Acceptance checks, in order: correct woman, no swap on other people, face not swimming inside the clip, skin color close to the neck and forehead, eyes and mouth still the target’s size.

### C — Full encode

One FFmpeg process. VideoToolbox decodes the source. VideoToolbox encodes H.264. AAC is stream-copied, not re-encoded.

For frame `i`:

- If `i` is outside every range, write the decoded frame unchanged.
- If `i` is inside a range, load `geometry/i.npz`, run the swapper on the crop, apply the quality steps below, paste, write that frame.

Queue depth stays small (about 8–16 frames). 640×360 BGR is ~0.7 MB a frame, so the queue is a few megabytes. `video_memory_strategy` is `tolerant` so the one swapper session stays loaded. With 16 GB, do not also load a face enhancer.

Quality steps that stay inside this paste, because they are cheap next to ONNX:

- LAB mean/std match of the swapped crop to the target face crop, masked to skin (FR-9).
- Add back a reduced high-frequency residual from the target crop so skin is not flat (FR-8). Strength low enough that the source identity remains.
- Keep `face_swapper_weight` at or below `0.65` on the first accepted preview so target eye, nose, and lip size stay put (FR-10). Move it only after the preview looks too little like the source.

---

## 4. Can the swapped face be generated beforehand?

Partly.

| Piece | Before the full run? | Why |
|-------|----------------------|-----|
| Source embedding and swapper source tensor | Yes | The source image never changes. |
| Reference embedding | Yes | The reference image never changes. |
| Which timestamps to swap | Yes | The target file never changes. |
| Smoothed landmarks, warp matrix, mask | Yes | Depends only on the target, which is fixed. |
| Final swapped pixels for every frame | No, not as a separate “model” | The swapper needs that frame’s pose, expression, and lighting. Pre-rendering every included frame is the full job itself. |
| A newly trained face model | No | One photo cannot train a swapper, and it would miss the time budget. |

What you can pre-render is the **preview set** in step B. Those frames are the quality contract. The full run reuses the same embedding, the same matrices, and the same paste settings, so it should match the preview.

---

## 5. Settings locked to this Mac

Use these unless a preview says otherwise. They match M1 + 16 GB + CoreML + a 360p file.

| Setting | Value | Reason |
|---------|-------|--------|
| Execution provider | `coreml` | Only GPU provider installed. If the log shows `CPUExecutionProvider` taking the swapper, stop and fix that before a full run. |
| Processors | `face_swapper` only | Enhancer and expression restorer blow the time budget on this GPU. |
| Swapper model | `inswapper_128_fp16` | Smallest model that still holds identity. FP16 suits CoreML and 16 GB. |
| Pixel boost | `128x128` | Native size of that model. `256` and `512` multiply swaps per frame. |
| Face detector (scan only) | `yolo_face` | Used in A2, not during the encode. |
| Selector | reference embedding from `data/reference` | Not “one” and not “many”. Other faces stay original. |
| Reference distance | `0.30`, then bridge ≤ 8 frames | Tuned after you see the contact sheet, not before. |
| Video memory | `tolerant` | Keeps the session resident. 16 GB can hold one swapper. |
| Thread count | `4` | The four performance cores. Extra threads fight CoreML on this chip. |
| Workflow | memory queue, depth 8–16 | No temp PNG directory. |
| Encoder | `h264_videotoolbox`, audio copy | Hardware encode. Do not re-encode AAC. |
| Output size | 640×360, source frame rate | No scale step. |
| `analyse_video` | skipped | File is already known. |
| Audio and voice processors | off | Swap-only job. |

CLI shape once the project command exists (paths quoted because the file names contain spaces):

```bash
python facefusion.py project-run \
  --source "data/source/WhatsApp Image 2026-11-27 at 19.01.16.jpeg" \
  --reference "data/reference/Screenshot 2026-11-29 at 7.10.00 PM.png" \
  --target "data/target/<target>.mp4" \
  --output "data/output/preview_or_full.mp4" \
  --execution-providers coreml \
  --execution-thread-count 4 \
  --video-memory-strategy tolerant \
  --face-swapper-model inswapper_128_fp16 \
  --face-swapper-pixel-boost 128x128 \
  --face-swapper-weight 0.65
```

Two subcommands are enough: `project-prepare` (A1–A4) and `project-run` (B or C). `project-run --preview` swaps the sample frames only.

---

## 6. Time estimate

These are planning numbers for **this machine and this file**. They are not a measurement. The 30+ hour baseline in the requirements is about **4–5 seconds per frame** on all 28,388 frames (28,388 × 4.5 s ≈ 35.5 h), which matches a CPU, strict-memory, disk-PNG run that redoes detection every frame.

A present frame after this plan is: cached warp + one 128×128 CoreML swap + a small paste. A reasonable planning range on this M1 is **6–12 fps** of included frames. Use **8 fps** as the working figure until a 30-second slice proves otherwise. Absent frames cost decode plus encode only, on the order of **1–2 ms** each, inside the same FFmpeg pass.

Included-frame ratio is unknown until A2 writes the shot list. The table uses three assumptions.

| Included frames | Share of 28,388 | Prepare (once) | Full swap at 8 fps | Encode overhead | First full run | Later run (cache kept) |
|-----------------|-----------------|----------------|--------------------|-----------------|----------------|------------------------|
| 28,388 | 100% | 15–25 min | ~59 min | ~3 min | **~80–90 min** | **~60–65 min** |
| 19,872 | 70% | 15–25 min | ~41 min | ~3 min | **~60–70 min** | **~45 min** |
| 11,355 | 40% | 15–25 min | ~24 min | ~3 min | **~45–55 min** | **~30 min** |

How to read that:

- **Under 1 hour is the commitment** when she is on screen about 70% or less, at about 8 fps, with the cache already built. That is the likely case for a video that is not a single unbroken close-up, but A2 has to confirm it.
- **15–30 minutes for the whole file is not the plan on this M1** unless the shot list shows she is on screen well under half the time **and** a timed slice holds about 15 fps. Do not schedule on the stretch number.
- Prepare time is paid once. Re-runs, weight tweaks, and a second encode skip A1–A4.
- If CoreML is not actually executing the swapper, expect to fall back near the old multi-hour runtime. The first 30-second slice must print the provider name before you launch the full file.

Check after the first slice:

```text
included_frames / measured_swap_fps  +  prepare_minutes
```

Example: 20,000 included frames at 8 fps → 42 minutes of swap, plus the prepare time you already spent.

---

## 7. Build order (shortest path that still lets you reject a bad look)

1. **Prepare identity + presence + contact sheet.** No swapper loaded. You only confirm the timestamps.
2. **Edit the shot list** if the sheet shows the wrong woman or a missed entrance. Change the distance or a range, then rebuild the sheet. Geometry is regenerated only for ranges that changed.
3. **Preview swap** of the sample frames with the locked settings in section 5. This is the UI.
4. **One 30-second included slice** with stage timings (decode, swap, paste, encode) to replace the 8 fps assumption.
5. **Full file** only after the preview looks stable and the slice fps predicts under an hour. Output is one file, original frame count, original audio timing.

Failure handling during step 5: the shot list is the checkpoint. A resumed run encodes from the last finished range boundary into a new segment and concatenates with the stream copy. Ranges already encoded are not swapped again.

---

## 8. What “done” means

- Output duration, frame count (28,388), and frame rate match the target. Audio stays in sync.
- Frames outside the accepted shot list are bit-identical in content to the original (same pixels after decode, not a second generation).
- Frames inside a range keep her identity from `data/source`, her face size and feature placement from the target, and a skin tone that meets the forehead and neck.
- A second full run with an unchanged cache does not repeat detection.
- The log records CoreML for the swapper, included frame count, and wall time per stage.
