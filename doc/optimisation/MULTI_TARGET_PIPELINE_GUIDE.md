# Multi-Target Fixed-Source Pipeline Guide

This guide explains how to run the validated **v1 Apple M1 CoreML pipeline** (`hyperswap_1a_256`, `CoreML MLProgram + ALL`, `xseg_1` + 68-pt hull, split LAB `L=0.65 / ab=0.30`, VideoToolbox + AAC copy) on **any new target video and reference image** while keeping the **same shared source face** (`data/source/`) and keeping **Project 1's files, caches, outputs, and docs 100% untouched**.

---

## 1. Isolated Folder Layout (`data/` is Gitignored)

```mermaid
flowchart LR
    classDef shared fill:#ECFDF5,stroke:#059669,color:#065F46,stroke-width:2px
    classDef p1 fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A,stroke-width:1.5px
    classDef p2 fill:#F5F3FF,stroke:#7C3AED,color:#5B21B6,stroke-width:2px

    S["Shared Fixed Source<br/>data/source/ (reused by all jobs)"]:::shared

    subgraph P1["Project 1 (--job omitted / default — UNTOUCHED)"]
        P1I["data/target/ + data/reference/"]:::p1
        P1O["data/analysis/, data/cache/, data/output/final_swapped.mp4"]:::p1
        P1I --> P1O
    end

    subgraph P2["Any New Video (--job video2, --job video3, ...)"]
        P2I["data/jobs/&lt;job&gt;/target/ + reference/<br/>(or pass --target &amp; --reference flags)"]:::p2
        P2O["data/jobs/&lt;job&gt;/analysis/, cache/, output/final_swapped.mp4"]:::p2
        P2I --> P2O
    end

    S --> P1I
    S --> P2I
```

---

## 2. How to Add a New Target Video & Reference Image

Pick a job name (for example `video2`) and put your new files in either of two ways:

### Option A — Folder Convention (Recommended)
Create the isolated job folders and drop in 1 target video + 1 reference face screenshot:
```bash
mkdir -p data/jobs/video2/target data/jobs/video2/reference
# Copy your new target video into:     data/jobs/video2/target/
# Copy your new reference image into:  data/jobs/video2/reference/
# (Source stays automatically loaded from data/source/!)
```

### Option B — Explicit File Paths
Pass `--target` and `--reference` directly on the CLI while still isolating caches/outputs under `--job video2`:
```bash
--job video2 --target "/path/to/new_video.mp4" --reference "/path/to/new_ref.png"
```

---

## 3. Running the Same Proven v1 Pipeline on the New Video

The script automatically adapts to **any video resolution, aspect ratio (landscape or portrait), frame rate, and duration**, and `--bitrate auto` automatically scales the `h264_videotoolbox` bitrate to match the new video's quality (`~1800k` for 360p, `~4500k` for 720p, `~8500k` for 1080p, or `1.25×` source bitrate).

### Step-by-Step (Recommended — lets you check preview before full encode)
```bash
# 1. Presence scan (resumable, skips fairface classifier)
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py scan --job video2

# 2. Identity pack + shot list + contact sheet
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py prepare-shotlist --job video2

# 3. Preview sheet (24 pairs + weight calibration + HTML viewer) & 30s video slice
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py preview --job video2
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py slice --job video2 --seconds 30

# 4. Build smoothed geometry pack & run full checkpointed encode
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py prepare-geometry --job video2
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py run --job video2
```

### One-Command Full Run (`run-all`)
Once you trust the threshold (`0.30` default), run the entire pipeline in one command:
```bash
OMP_NUM_THREADS=1 venv/bin/python project_specific/fixed_pipeline.py run-all --job video2
```

### Output Locations for `--job video2`
- Presence log & summary: `data/jobs/video2/analysis/reference_frames.jsonl` & `reference_frames_summary.json`
- Preview report & contact sheet: `data/jobs/video2/cache/preview_report.html`, `presence_contact.jpg`
- 30s slice: `data/jobs/video2/output/preview_slice_30s.mp4`
- Final video: `data/jobs/video2/output/final_swapped.mp4`
