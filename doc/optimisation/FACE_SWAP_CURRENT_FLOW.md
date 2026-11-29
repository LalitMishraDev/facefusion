# Current FaceFusion Face-Swap Architecture & Flowcharts

**Codebase Version:** FaceFusion `3.9.2`  
**Related Document:** [OPTIMISATION_REQUIREMENTS.md](./OPTIMISATION_REQUIREMENTS.md)  
**Visual Diagram:** [face_swap_current_flow.svg](./face_swap_current_flow.svg)

---

## 1. Visual Overview (SVG Architecture & Bottleneck Map)

![FaceFusion Current Face-Swap Pipeline & Bottleneck Map](./face_swap_current_flow.svg)

> **Legend:** Blue = standard step · Red = speed bottleneck (repeated per-frame / I/O / serialized inference) · Amber = visual quality defect point (wobbly alignment / cartoonish crop / skin mismatch / proportion shift).

---

## 2. End-to-End Video Pipeline Flowchart

![End-to-End Video Pipeline Flow](./end_to_end_pipeline_flow.svg)

```mermaid
flowchart TD
    classDef std fill:#EFF6FF,stroke:#3B82F6,color:#1E3A8A,stroke-width:1.5px
    classDef slow fill:#FEF2F2,stroke:#DC2626,color:#991B1B,stroke-width:2px

    subgraph Setup["1. One-Time Startup & Setup"]
        A["CLI / UI Entry (facefusion.py -> core.cli)"]:::std
        B["pre_check() & apply_args() -> state_manager"]:::std
        C["common_pre_check() & face_swapper.pre_process()"]:::std
        D["conditional_process() -> image_to_video.process()"]:::std
        E["analyse_video() -> content_analyser scans target"]:::slow
        F["clear() & setup() temp directory"]:::std
        A --> B --> C --> D --> E --> F
    end

    subgraph Strategy["2. Frame Processing Strategy"]
        G{"workflow_strategy"}:::std
        H1["extract_frames(): FFmpeg writes all frames to disk"]:::slow
        H2["process_disk_frames(): read -> swap -> write per frame"]:::slow
        H3["merge_frames(): FFmpeg encodes disk frames"]:::slow
        I1["process_memory_frames(): ThreadPoolExecutor + video_manager"]:::std
        G -- "disk" --> H1 --> H2 --> H3
        G -- "memory" --> I1
    end

    subgraph Finalize["3. Merge, Audio & Cleanup"]
        L["processor_module.post_process()"]:::std
        M["restore_audio() -> finalize_video() -> clear()"]:::std
        L --> M
    end

    F --> G
    H3 --> L
    I1 --> L
```

---

## 3. Per-Frame `face_swapper` Hot Loop Flowchart

![Per-Frame face_swapper Execution & ONNX Flow](./per_frame_swap_flow.svg)

Every frame in the target video (~22,500–27,000 frames for a 15-minute video) currently executes this full loop:

```mermaid
flowchart TD
    classDef std fill:#EFF6FF,stroke:#3B82F6,color:#1E3A8A,stroke-width:1.5px
    classDef slow fill:#FEF2F2,stroke:#DC2626,color:#991B1B,stroke-width:2px
    classDef defect fill:#FFFBEB,stroke:#D97706,color:#92400E,stroke-width:2px

    subgraph Wrapper["workflows/core.py :: process_temp_frame (Per Frame)"]
        F0["Frame N enters process_temp_frame()"]:::std
        F1["read_static_images(source_paths) & reference frame"]:::slow
        F2["extract_vision_mask() + unused audio/voice frame checks"]:::std
        F0 --> F1 --> F2
    end

    subgraph Detect["Source & Target Face Resolution (Per Frame)"]
        S1["extract_source_face(): re-runs lookup even though source is FIXED"]:::slow
        T1{"face_tracker_score > 0?"}:::std
        T2["track_faces()"]:::std
        T3["Default (0.0): get_static_faces() -> detect + 5/68 landmarks + embed + filter"]:::slow
        T1 -- "Yes" --> T2
        T1 -- "No" --> T3
    end

    subgraph Swap["face_swapper.swap_face() & forward_swap_face()"]
        W1["warp_face_by_face_landmark_5(): unsmoothed 5-pt estimateAffinePartial2D -> WOBBLY 60%"]:::defect
        W2["box / occlusion masks + implode_pixel_boost() + prepare_crop_frame()"]:::std
        W3["prepare_source_embedding() + balance_source_embedding() every frame"]:::slow
        W4["conditional_thread_semaphore() serializes ONNX calls"]:::slow
        W5["face_swapper.run(): source eye/nose/lip sizes + 10% CARTOONISH crop"]:::defect
        W6["normalize_crop_frame() + explode_pixel_boost() + area/region masks"]:::std
        W7["paste_back(): raw alpha blend, NO skin color match or 68-pt geometry lock"]:::defect
        W1 --> W2 --> W3 --> W4 --> W5 --> W6 --> W7
    end

    F2 --> S1
    F2 --> T1
    S1 --> W1
    T2 --> W1
    T3 --> W1
```

---

## 4. Key Module Reference

| Stage | Module / Function | Current Behavior |
|-------|-------------------|------------------|
| CLI & Workflow Routing | `facefusion/core.py`, `facefusion/workflows/image_to_video.py` | Validates args/models and runs `analyse_video` → frame loop → `restore_audio` → `finalize_video` |
| Video Frame Execution | `facefusion/workflows/to_video.py` | Supports `disk` (extract → process → merge) and `memory` (`process_memory_frames`) via `ThreadPoolExecutor` |
| Per-Frame Orchestration | `facefusion/workflows/core.py` (`process_temp_frame`) | Re-fetches reference frame, reads static source images, checks audio/voice frames, and runs each processor |
| Face Detection & Selection | `facefusion/face_selector.py` (`select_faces`) | Defaults to `face_tracker_score = 0.0` (per-frame `get_static_faces`, no cross-frame tracking) |
| Geometry & Blending | `facefusion/face_helper.py` (`warp_face_by_face_landmark_5`, `paste_back`) | Uses 5-point `estimateAffinePartial2D` without temporal smoothing; `paste_back` blends without color transfer |
| Face Swapper Processor | `facefusion/processors/modules/face_swapper/core.py` | Re-runs `extract_source_face`, `prepare_source_embedding` / `balance_source_embedding`, and `conditional_thread_semaphore()` per frame |
