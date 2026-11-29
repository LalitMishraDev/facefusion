# FaceFusion — Project Context

**Version:** 3.9.2  
**License:** OpenRAIL-AS  
**Purpose:** Industry-leading face manipulation platform for images and video.

This document describes how the codebase is structured and how processing flows from CLI/UI entry to final output. Use it as working context when developing, debugging, or extending FaceFusion.

---

## 1. High-level overview

FaceFusion takes **source** media (faces / audio) and a **target** image or video, runs a chain of **processors** (face swap, enhance, lip sync, etc.), and writes an **output** file.

Users interact through:

| Mode | Command | Description |
|------|---------|-------------|
| UI | `run` | Gradio web UI |
| Headless | `headless-run` | Single job via CLI (no UI) |
| Batch | `batch-run` | Cartesian product of source/target patterns |
| Jobs | `job-*` | Draft → queue → run multi-step jobs |
| Benchmark | `benchmark` | Performance measurement |
| Download | `force-download` | Prefetch ONNX models |

Entry point:

```
python facefusion.py [command] [options]
```

`facefusion.py` sets `OMP_NUM_THREADS=1`, runs conda setup, then calls `facefusion.core.cli()`.

Installation entry: `install.py` → `facefusion.installer` (installs deps / ONNX Runtime variants: default, CUDA, DirectML, OpenVINO, QNN).

---

## 2. Repository layout

```
facefusion.py              # CLI entry
install.py                 # Dependency installer entry
facefusion.ini             # Default / override config (INI)
requirements.txt           # Core Python deps
facefusion/                # Main package
  core.py                  # CLI routing, pre-checks, process orchestration
  program.py               # argparse program composition
  args.py                  # Apply / reduce CLI args into state
  state_manager.py         # Global CLI/UI state
  config.py                # Reads facefusion.ini
  inference_manager.py     # ONNX Runtime session pools
  execution.py             # Execution providers / devices
  download.py              # Model hash + source downloads
  content_analyser.py      # Content safety / NSFW gate
  face_*.py                # Face pipeline (detect, landmark, select, mask, …)
  ffmpeg.py / ffprobe.py   # Media I/O via FFmpeg/FFprobe
  processors/              # Pluggable frame processors
    modules/<name>/core.py
  workflows/               # image-to-image / image-to-video pipelines
  jobs/                    # Job filesystem store + runner
  uis/                     # Gradio UI layouts + components
  locales.py / translator.py
tests/                     # Unit / CLI tests
.jobs/                     # Job status folders (drafted/queued/completed/failed)
.assets/models/            # Downloaded ONNX models (local)
```

System dependencies required at runtime: **Python ≥ 3.10**, **curl**, **ffmpeg**, **ffprobe**.

Core Python stack: Gradio, NumPy, OpenCV (headless), ONNX / ONNX Runtime, SciPy, tqdm.

---

## 3. Startup and command routing

```
facefusion.py
  → conda.setup()
  → core.cli()
       → pre_check()          # Python version + curl/ffmpeg/ffprobe
       → create_program()     # argparse from program.py
       → validate_args()
       → apply_args() → state_manager
       → route(args)
```

`route()` dispatches by `state_manager['command']`:

- **force-download** — download all processor/common models for a scope
- **benchmark** — run benchmarker UI/flow
- **job-list / create / submit / delete / add-step / …** — job manager (no processing)
- **run** — load UI layouts, `uis.core.init()` + `launch()`
- **headless-run** — create one-step job → submit → run
- **batch-run** — expand patterns into many steps → run
- **job-run / job-run-all / job-retry / …** — job runner

Before processing, `common_pre_check()` validates `content_analyser` integrity (hash gate), and `processors_pre_check()` runs each selected processor’s `pre_check()`.

---

## 4. State and configuration

### State manager

`state_manager` holds two parallel state dicts: **`cli`** and **`ui`**.

- `app_context.detect_app_context()` inspects the call stack: code under `facefusion/uis` → `ui`, under `facefusion/jobs` or elsewhere → `cli`.
- `init_item` writes both; `set_item` / `get_item` use the active context.
- `sync_state` / `sync_item` copy UI → CLI when needed.

### Config

`facefusion.ini` sections map to CLI groups: paths, face_detector, face_landmarker, face_selector, face_masker, processors, uis, execution, memory, etc.  
`config.get_str_value` / `get_str_list` supply defaults when CLI flags are omitted.  
`--config-path` can point at an alternate INI.

### Args

`program.py` builds composable `ArgumentParser` fragments (paths, patterns, face options, processors, execution, …).  
Processors register their own args via `register_args`.  
`args.apply_args` pushes parsed values into state; `reduce_step_args` / `reduce_job_args` / `collect_job_args` shape what is stored on jobs vs steps.

---

## 5. Processing pipeline

### Workflow mode detection

`conditional_process()`:

1. If `workflow_mode == 'auto'`, detect from target: video → `image-to-video`, else `image-to-image`.
2. Run each processor’s `pre_process('output')`.
3. Dispatch:
   - `image_to_image.process(start_time)`
   - `image_to_video.process(start_time)`

### Image → image (`workflows/image_to_image.py`)

Task chain:

1. `analyse_image` — content analyser on target  
2. `clear` / `setup` — temp directory  
3. `prepare_image` — FFmpeg copy/scale into temp  
4. `process_image` — read temp frame → `process_temp_frame` → write; processor `post_process`  
5. `finalize_image` — FFmpeg finalize to output path  
6. `clear`

### Image → video (`workflows/image_to_video.py`)

Task chain:

1. `analyse_video`  
2. `clear` / `setup`  
3. Strategy:
   - **disk**: extract frames → process disk frames → merge frames  
   - **memory**: process frames in memory  
4. `restore_audio`  
5. `finalize_video`  
6. `clear`

### Per-frame processing (`workflows/core.process_temp_frame`)

For each frame, builds an inputs dict and runs every selected processor in order:

```
reference_vision_frame
source_vision_frames
source_audio_frame / source_voice_frame
target_vision_frames
temp_vision_frame / temp_vision_mask
  → processor.process_frame(inputs) → updated frame + mask
  → merge mask back into vision frame
```

`process_manager` tracks start / stop / checking so long runs and model loads can cooperate with cancellation.

---

## 6. Face pipeline (shared modules)

Used heavily by face-aware processors (especially face swapper):

| Module | Role |
|--------|------|
| `face_detector` | Detect faces (retinaface, scrfd, yolo_face, yunet, many, …) |
| `face_landmarker` | Facial landmarks |
| `face_recognizer` | Face embeddings / identity |
| `face_classifier` | Age / gender / race attributes |
| `face_selector` | Which faces to process (reference, order, filters) |
| `face_masker` | Box / occlusion / region / area masks |
| `face_creator` | Compose face objects, average identities |
| `face_helper` | Warp / paste-back geometry |
| `face_tracker` | Temporal face tracking (video) |
| `face_store` / `frame_store` | Caching across frames |
| `voice_extractor` | Voice isolation for lip sync |

Models are ONNX files under `.assets/models/`, downloaded via hash+source URLs when missing.

---

## 7. Processors (plugins)

Location: `facefusion/processors/modules/<name>/`.

Loaded dynamically by `processors.core.load_processor_module`. Each module’s `core.py` **must** implement:

- `get_inference_pool` / `clear_inference_pool`
- `register_args` / `apply_args`
- `get_common_modules`
- `pre_check` / `pre_process` / `post_process`
- `process_frame`

Built-in processors:

| Processor | Purpose |
|-----------|---------|
| `face_swapper` | Swap source face onto target |
| `deep_swapper` | Deep model–based swap |
| `face_enhancer` | Upscale / enhance faces |
| `face_editor` | Expression / pose edits (LivePortrait-style) |
| `expression_restorer` | Restore original expressions |
| `age_modifier` | Age transformation |
| `lip_syncer` | Lip sync from audio |
| `frame_enhancer` | Full-frame enhancement |
| `frame_colorizer` | Colorize frames |
| `background_remover` | Remove / fill background |
| `face_debugger` | Overlay debug visualizations |

Selection via `--processors` (or INI `[processors]`). Order matters: they run sequentially on each frame.

Shared processor helpers: `pixel_boost`, `live_portrait`.

---

## 8. Inference and execution

`inference_manager`:

- Maintains separate ONNX `InferenceSession` pools for `cli` and `ui`.
- Keys sessions by module + models + device id + providers.
- Can share pools between CLI and UI when safe (except known CUDA arena-leak ORT versions).
- Creates sessions via `execution.create_inference_providers`.

Execution options (state / CLI):

- `execution_providers` — e.g. CPU, CUDA, CoreML, DirectML, OpenVINO, …
- `execution_device_ids`
- `execution_thread_count`
- `video_memory_strategy` — memory vs speed tradeoffs for video

---

## 9. Jobs system

Filesystem-backed queue under `--jobs-path` (default `.jobs/`):

```
.jobs/
  drafted/   *.json
  queued/
  completed/
  failed/
```

Job JSON: version, dates, list of **steps** (each step is a set of processing args).

Lifecycle:

1. `job-create` → drafted  
2. `job-add-step` / remix / insert / remove  
3. `job-submit` → queued (steps marked queued)  
4. `job-run` → `job_runner.run_job(..., process_step)`  
5. Success → completed; failure → failed; `job-retry` requeues failed

`process_step` (in `core.py`) re-applies step args into state and calls `conditional_process()`.

**headless-run** and **batch-run** are convenience wrappers that create + submit + run a job without the UI.

---

## 10. UI (Gradio)

`uis/core.py`:

- Disables Gradio analytics; sets Gradio temp dir under app temp path.
- Loads layout modules from `uis/layouts/` (`default`, `webcam`, `benchmark`, `jobs`).
- Layout contract: `pre_check`, `render`, `listen`, `run`.
- Components live in `uis/components/` (source/target, processors, face options, preview, job manager, etc.) and register into a global component registry.

`python facefusion.py run` is the interactive path; preview and instant runner call into the same workflow/processor stack as headless mode.

---

## 11. Media I/O

- **FFmpeg** (`ffmpeg.py` + `ffmpeg_builder.py`): copy/scale images, extract/merge video frames, audio restore/replace, finalize outputs.
- **FFprobe** (`ffprobe.py`): media metadata (resolution, FPS, duration).
- **vision.py**: read/write images and video frames, resolution/FPS helpers, masks.
- **audio.py**: audio frames for lip sync / voice.
- **temp_helper.py**: per-target temp directories and paths.
- **streamer.py** / **camera_manager.py**: webcam / streaming paths (UI webcam layout).

---

## 12. Downloads and assets

- Models declared per processor in `create_static_model_set(download_scope)`.
- Each model entry: metadata, `hashes` (.hash URLs/paths), `sources` (.onnx URLs/paths), plus model-specific options (size, template, mean/std).
- `download.conditional_download_hashes` / `conditional_download_sources` fetch into `.assets/models/` when needed.
- `force-download` walks all processors + shared modules and downloads for a given `download_scope`.

---

## 13. Cross-cutting concerns

| Concern | Module(s) |
|---------|-----------|
| Logging | `logger.py` + `log_level` state |
| i18n | `locales.py` + `translator.py` |
| Types | `types.py`, processor `types.py` |
| Choices / enums | `choices.py` |
| Process lifecycle | `process_manager.py` |
| Threading | `thread_helper.py` |
| Exit / signals | `exit_helper.py` (SIGINT → graceful hard exit) |
| Content policy | `content_analyser.py` (blocks certain content; integrity-checked) |
| Metadata | `metadata.py` (name, version, license, URL) |

---

## 14. Typical mental model for changes

1. **New CLI option** → `program.py` (+ optionally `facefusion.ini` / `locales`) → `args.apply_args` / job_store keys if it must persist on jobs.  
2. **New processor** → `processors/modules/<name>/` implementing the required methods → selectable via `--processors`.  
3. **Change face detection / selection** → `face_detector` / `face_selector` / related face_* modules (affects all face processors).  
4. **Change image vs video flow** → `workflows/to_image.py`, `to_video.py`, or `workflows/core.py` frame loop.  
5. **UI control** → `uis/components/` + wire in a layout under `uis/layouts/`.  
6. **Job behavior** → `jobs/job_manager.py` / `job_runner.py`.

---

## 15. Quick command cheat sheet

```bash
# UI
python facefusion.py run

# Single headless run
python facefusion.py headless-run -s SOURCE -t TARGET -o OUTPUT --processors face_swapper

# Batch
python facefusion.py batch-run -s 'sources/*' -t 'targets/*' -o 'out/{index}_{target_name}{target_extension}'

# Prefetch models
python facefusion.py force-download

# Jobs
python facefusion.py job-create my-job
python facefusion.py job-add-step my-job -s SOURCE -t TARGET -o OUTPUT --processors face_swapper
python facefusion.py job-submit my-job
python facefusion.py job-run my-job
```

Official docs: https://docs.facefusion.io  
Project site: https://facefusion.io

---

*Generated as local working context for this repository (FaceFusion 3.9.2).*
