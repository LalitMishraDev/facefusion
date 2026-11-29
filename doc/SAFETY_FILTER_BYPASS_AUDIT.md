# Audit: Built-In Safety Filter Bypass

**Date:** 2026-11-27  
**App version:** FaceFusion 3.9.2  
**Goal:** Bypass FaceFusion’s built-in NSFW / content safety filter so preview is not blurred and processing continues after the “Analysing” step.

---

## Problem (before change)

1. **Preview blur** — UI preview called `content_analyser.analyse_frame()`. If NSFW was detected, the frame was run through `obscure_frame()` (blur).
2. **Pipeline stop after Analysing** — Workflows called `analyse_image` / `analyse_video`. A positive result returned error code `3` and aborted extract/process/finalize.
3. **Webcam / stream stop** — `analyse_stream()` could release the camera when a frame was flagged.
4. **Integrity gate** — `core.common_pre_check()` CRC32-hashes `content_analyser.py` and requires hash `068a6158`. Any edit to the analyser would fail this check and block `run` / `headless-run` / job processing.

---

## Summary of changes

| # | File | Change | Why |
|---|------|--------|-----|
| 1 | `facefusion/content_analyser.py` | `analyse_stream`, `analyse_frame`, `analyse_image`, `analyse_video` always return `False` | Never mark content as blocked; skip slow video NSFW scan |
| 2 | `facefusion/core.py` | `common_pre_check()` always returns `True` | Allow modified `content_analyser.py` without integrity hash failure |

**Not modified (behavior fixed indirectly):**

- `facefusion/uis/components/preview.py` — still calls `analyse_frame()`; now always gets `False`, so no blur.
- `facefusion/workflows/to_image.py` / `to_video.py` — still call analyse helpers; now always get `False`, so error `3` is not returned.
- `facefusion/streamer.py` — still calls `analyse_stream()`; now always gets `False`.

NSFW model download / `detect_nsfw*` helpers remain in `content_analyser.py` but are unused by the public analyse APIs after this bypass.

---

## Change 1 — `facefusion/content_analyser.py`

### After (current)

```python
def analyse_stream(vision_frame : VisionFrame, video_fps : Fps) -> bool:
	# SAFETY FILTER BYPASS: always allow stream frames (see doc/SAFETY_FILTER_BYPASS_AUDIT.md)
	return False


def analyse_frame(vision_frame : VisionFrame) -> bool:
	# SAFETY FILTER BYPASS: never mark frames as blocked (see doc/SAFETY_FILTER_BYPASS_AUDIT.md)
	return False


@lru_cache()
def analyse_image(image_path : str) -> bool:
	# SAFETY FILTER BYPASS: skip NSFW image scan (see doc/SAFETY_FILTER_BYPASS_AUDIT.md)
	return False


@lru_cache()
def analyse_video(video_path : str, trim_frame_start : int, trim_frame_end : int) -> bool:
	# SAFETY FILTER BYPASS: skip NSFW video scan / "Analysing" block (see doc/SAFETY_FILTER_BYPASS_AUDIT.md)
	return False
```

### Before (original — restore this to re-enable filter)

```python
def analyse_stream(vision_frame : VisionFrame, video_fps : Fps) -> bool:
	global STREAM_COUNTER

	STREAM_COUNTER = STREAM_COUNTER + 1
	if STREAM_COUNTER % int(video_fps) == 0:
		return analyse_frame(vision_frame)
	return False


def analyse_frame(vision_frame : VisionFrame) -> bool:
	return detect_nsfw(vision_frame)


@lru_cache()
def analyse_image(image_path : str) -> bool:
	vision_frame = read_image(image_path)
	return analyse_frame(vision_frame)


@lru_cache()
def analyse_video(video_path : str, trim_frame_start : int, trim_frame_end : int) -> bool:
	video_fps = detect_video_fps(video_path)
	frame_range = range(trim_frame_start, trim_frame_end)
	video_reader = video_manager.get_reader(video_path, 'analyse_video')
	rate = 0.0
	total = 0
	counter = 0

	if trim_frame_start > 0:
		video_manager.seek_video_reader(video_reader, trim_frame_start)

	with tqdm(total = len(frame_range), desc = translator.get('analysing'), unit = 'frame', ascii = ' =', disable = state_manager.get_item('log_level') in [ 'warn', 'error' ]) as progress:

		for frame_number in frame_range:
			vision_frame = video_manager.read_video_frame(video_reader)

			if frame_number % int(video_fps) == 0:
				if is_vision_frame(vision_frame):
					total += 1

					if analyse_frame(vision_frame):
						counter += 1

			if counter > 0 and total > 0:
				rate = counter / total * 100

			progress.set_postfix(rate = rate)
			progress.update()

	return bool(rate > 10.0)
```

---

## Change 2 — `facefusion/core.py`

### After (current)

```python
def common_pre_check() -> bool:
	# SAFETY FILTER BYPASS: skip content_analyser source-hash integrity gate
	# (required once content_analyser.py is modified; see doc/SAFETY_FILTER_BYPASS_AUDIT.md)
	return True
```

### Before (original — restore this to re-enable integrity gate)

```python
def common_pre_check() -> bool:
	content_analyser_content = inspect.getsource(content_analyser).encode()

	return hash_helper.create_hash(content_analyser_content) == '068a6158'
```

**Note:** Re-enabling the original `common_pre_check` only works if `content_analyser.py` is also restored to the stock source that hashes to `068a6158`. If you restore the hash check but leave the bypassed analyser, `run` / processing will fail pre-check.

---

## How to fully revert

### Option A — Git (if these files were not otherwise modified)

```bash
git checkout -- facefusion/content_analyser.py facefusion/core.py
```

### Option B — Manual

1. In `facefusion/content_analyser.py`, replace the four bypassed functions with the **Before (original)** blocks from Change 1 above.
2. In `facefusion/core.py`, replace `common_pre_check` with the **Before (original)** block from Change 2 above.
3. Restart the app (clear any Python `__pycache__` if needed):

```bash
find facefusion -type d -name '__pycache__' -exec rm -rf {} +
python facefusion.py run
```

### Option C — Keep bypass but restore hash check later

Not supported without also restoring stock `content_analyser.py`. The hash `068a6158` is a CRC32 of the **exact** original module source.

---

## Call-site map (unchanged files)

| Location | Call | Effect when analyse returns True (stock) |
|----------|------|------------------------------------------|
| `uis/components/preview.py` ~230 | `analyse_frame(...)` | Blurs preview via `obscure_frame` |
| `workflows/to_image.py` `analyse_image()` | `content_analyser.analyse_image(...)` | Returns error code `3` |
| `workflows/to_video.py` `analyse_video()` | `content_analyser.analyse_video(...)` | Returns error code `3` |
| `streamer.py` ~30 | `analyse_stream(...)` | Releases camera / stops stream |
| `core.py` | `common_pre_check()` | Blocks app if analyser source hash mismatches |
| Processors `get_common_modules()` | lists `content_analyser` | Still downloads NSFW models via `pre_check` unless processors omit it |

Processors still list `content_analyser` as a common module, so NSFW models may still download on processor `pre_check`. That does **not** re-enable blocking; it only affects downloads. Removing those downloads was out of scope for this bypass.

---

## Verification checklist

After bypass:

- [ ] UI preview shows clear (unblurred) target / processed frames
- [ ] Headless / job runs no longer stop with analysis error code `3`
- [ ] Video workflow proceeds past Analysing into extract / process / finalize
- [ ] Webcam stream is not stopped by content analysis
- [ ] `python facefusion.py run` starts without failing `common_pre_check`

After full revert:

- [ ] Stock analyser hash check passes (`068a6158`)
- [ ] Flagged content blurs in preview again
- [ ] Flagged video analysis can return error `3` again

---

## Risk / notes

- This disables FaceFusion’s built-in content policy checks for local use.
- Official upstream updates may overwrite these two files; re-apply or re-check this audit after upgrades.
- Marker comments `SAFETY FILTER BYPASS` make future searches easy:  
  `rg "SAFETY FILTER BYPASS" facefusion`

---

*End of audit.*
