import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import (
	CHECKPOINT_PATH,
	GEOMETRY_PACK_PATH,
	OUTPUT_DIR,
	PipelineConfig,
	ensure_dirs,
	init_facefusion_state,
)
from .engine import FixedPairSwapEngine, StageTimers
from .geometry import build_geometry_for_ranges, load_geometry_lookup
from .shot_list import load_shot_list


def _spawn_videotoolbox_decoder(target_path: Path) -> subprocess.Popen:
	cmd = [
		'ffmpeg', '-loglevel', 'error',
		'-hwaccel', 'videotoolbox',
		'-i', str(target_path),
		'-fps_mode', 'passthrough',
		'-pix_fmt', 'bgr24',
		'-f', 'rawvideo',
		'pipe:1',
	]
	return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _spawn_videotoolbox_encoder(
	out_video_only: Path,
	width: int,
	height: int,
	fps_rational: str,
	bitrate: str,
) -> subprocess.Popen:
	cmd = [
		'ffmpeg', '-y', '-loglevel', 'error',
		'-f', 'rawvideo',
		'-pix_fmt', 'bgr24',
		'-s', f'{width}x{height}',
		'-r', fps_rational,
		'-i', 'pipe:0',
		'-c:v', 'h264_videotoolbox',
		'-b:v', bitrate,
		'-pix_fmt', 'yuv420p',
		'-movflags', '+faststart',
		str(out_video_only),
	]
	return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _mux_audio_copy(video_only: Path, source_audio_video: Path, final_output: Path, start_sec: float = 0.0, duration_sec: Optional[float] = None) -> None:
	cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-i', str(video_only)]
	if start_sec > 0.0:
		cmd += ['-ss', f'{start_sec:.6f}']
	if duration_sec is not None:
		cmd += ['-t', f'{duration_sec:.6f}']
	cmd += [
		'-i', str(source_audio_video),
		'-map', '0:v:0',
		'-map', '1:a:0?',
		'-c:v', 'copy',
		'-c:a', 'copy',
		'-shortest',
		'-movflags', '+faststart',
		str(final_output),
	]
	subprocess.run(cmd, check=True)


def run_segment_encode(
	cfg: PipelineConfig,
	geom_lookup: Dict[int, Dict],
	start_frame: int,
	end_frame: int,
	output_path: Path,
	fps_rational: str,
	fps_float: float,
	resolution: Tuple[int, int],
	with_audio: bool = True,
	engines: Optional[List[FixedPairSwapEngine]] = None,
) -> Dict:
	"""Single-pass bounded-queue VideoToolbox decode -> swap included / passthrough absent -> encode."""
	ensure_dirs()
	width, height = resolution
	frame_bytes = width * height * 3

	if engines is None:
		n_workers = max(1, cfg.workers)
		engines = [FixedPairSwapEngine(cfg) for _ in range(n_workers)]
	else:
		n_workers = len(engines)

	timers = StageTimers()
	t_wall_start = time.perf_counter()

	# Bounded queues (8-16 frames -> ~10 MB RAM total for 640x360 BGR)
	decode_q: Queue = Queue(maxsize=12)
	encode_q: Queue = Queue(maxsize=12)
	errors: List[BaseException] = []

	decoder = _spawn_videotoolbox_decoder(cfg.target_path)
	tmp_video_only = output_path.with_suffix('.video_only.mp4')
	encoder = _spawn_videotoolbox_encoder(tmp_video_only, width, height, fps_rational, cfg.video_bitrate)

	def decoder_thread():
		try:
			stdout = decoder.stdout
			assert stdout is not None
			# Drain frames before start_frame frame-accurately
			for _ in range(start_frame):
				raw = stdout.read(frame_bytes)
				if len(raw) != frame_bytes:
					return
			for f_idx in range(start_frame, end_frame + 1):
				td0 = time.perf_counter()
				raw = stdout.read(frame_bytes)
				timers.decode_sec += (time.perf_counter() - td0)
				if len(raw) != frame_bytes:
					break
				frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
				decode_q.put((f_idx, frame))
		except BaseException as exc:
			errors.append(exc)
		finally:
			decode_q.put(None)
			decoder.kill()
			decoder.wait()

	def encoder_thread():
		try:
			stdin = encoder.stdin
			assert stdin is not None
			written = 0
			total_expected = end_frame - start_frame + 1
			while True:
				item = encode_q.get()
				if item is None:
					break
				f_idx, out_frame = item
				te0 = time.perf_counter()
				stdin.write(out_frame.tobytes())
				timers.encode_sec += (time.perf_counter() - te0)
				written += 1
				if written % 500 == 0:
					dt = time.perf_counter() - t_wall_start
					print(
						f'  encode progress: {written}/{total_expected} frames '
						f'(swapped={timers.frames_swapped}, passthrough={timers.frames_passthrough}, '
						f'elapsed={dt:.1f}s, overall={written/dt:.1f} fps)',
						flush=True,
					)
		except BaseException as exc:
			errors.append(exc)
		finally:
			if encoder.stdin:
				encoder.stdin.close()
			encoder.wait()

	dec_t = threading.Thread(target=decoder_thread, daemon=True)
	enc_t = threading.Thread(target=encoder_thread, daemon=True)
	dec_t.start()
	enc_t.start()

	try:
		if n_workers == 1:
			eng = engines[0]
			while True:
				item = decode_q.get()
				if item is None:
					break
				f_idx, frame = item
				geom = geom_lookup.get(f_idx)
				if geom is None:
					timers.frames_passthrough += 1
					encode_q.put((f_idx, frame))
				else:
					swapped = eng.swap_frame(frame, geom, timers)
					encode_q.put((f_idx, swapped))
		else:
			# Preserve exact frame order while running n_workers CoreML sessions in parallel
			pending = []
			with ThreadPoolExecutor(max_workers=n_workers) as pool:
				worker_idx = 0
				while True:
					item = decode_q.get()
					if item is None:
						break
					f_idx, frame = item
					geom = geom_lookup.get(f_idx)
					if geom is None:
						# Flush pending swapped frames before passthrough to keep strict order
						for pf, fut in pending:
							encode_q.put((pf, fut.result()))
						pending.clear()
						timers.frames_passthrough += 1
						encode_q.put((f_idx, frame))
					else:
						eng = engines[worker_idx % n_workers]
						worker_idx += 1
						fut = pool.submit(eng.swap_frame, frame, geom, timers)
						pending.append((f_idx, fut))
						if len(pending) >= n_workers * 2:
							pf, pfut = pending.pop(0)
							encode_q.put((pf, pfut.result()))
				for pf, pfut in pending:
					encode_q.put((pf, pfut.result()))
	finally:
		encode_q.put(None)
		dec_t.join()
		enc_t.join()

	if errors:
		raise errors[0]
	if timers.frames_swapped + timers.frames_passthrough == 0:
		dec_err = decoder.stderr.read().decode(errors='ignore') if decoder.stderr else ''
		raise RuntimeError(f'Decoder produced 0 frames: {dec_err}')
	if encoder.returncode != 0:
		err_txt = encoder.stderr.read().decode(errors='ignore') if encoder.stderr else ''
		raise RuntimeError(f'VideoToolbox encoder failed ({encoder.returncode}): {err_txt}')

	if with_audio:
		seg_dur = (end_frame - start_frame + 1) / fps_float
		_mux_audio_copy(tmp_video_only, cfg.target_path, output_path, start_sec=start_frame / fps_float, duration_sec=seg_dur)
		tmp_video_only.unlink(missing_ok=True)
	else:
		tmp_video_only.replace(output_path)

	wall = time.perf_counter() - t_wall_start
	stats = timers.summary(wall)
	stats['output_path'] = str(output_path)
	stats['start_frame'] = start_frame
	stats['end_frame'] = end_frame
	stats['swapper_model'] = cfg.swapper_model
	stats['swapper_providers'] = engines[0].swapper_providers
	stats['compute_units'] = cfg.compute_units
	stats['workers'] = n_workers
	stats['use_occlusion'] = cfg.use_occlusion
	stats['weight'] = cfg.swapper_weight
	return stats


def run_slice_validation(cfg: PipelineConfig, seconds: float = 30.0, output_path: Optional[Path] = None) -> Dict:
	"""Step 4: Run a real 30-second included slice with full One-Euro smoothing + quality fixes + audio copy."""
	ensure_dirs()
	init_facefusion_state(cfg.source_path, cfg.target_path)
	shot_list = load_shot_list()
	fps = float(shot_list['fps'])
	fps_rational = shot_list['fps_rational']
	resolution = tuple(shot_list['resolution'])
	frame_total = int(shot_list['frame_count'])

	# Pick the longest contiguous range so the 30s slice tests sustained face stability & real swap FPS
	longest = max(shot_list['ranges'], key=lambda r: r['frame_count'])
	slice_len = int(round(seconds * fps))
	start_frame = longest['start']
	end_frame = min(frame_total - 1, start_frame + slice_len - 1)

	# Gather shot-list ranges overlapping [start_frame, end_frame]
	slice_ranges = []
	for r in shot_list['ranges']:
		s = max(r['start'], start_frame)
		e = min(r['end'], end_frame)
		if s <= e:
			slice_ranges.append({'id': r['id'], 'start': s, 'end': e})

	print(f'Slice window: frames {start_frame}..{end_frame} ({end_frame-start_frame+1} frames, {seconds:.1f}s) covering {len(slice_ranges)} range(s)', flush=True)

	# Build smoothed geometry pack for just this slice (in memory, fast ~25s)
	pack = build_geometry_for_ranges(cfg, slice_ranges, fps, frame_total, save_path=None)
	geom_lookup = {}
	for i in range(len(pack['frame_indices'])):
		geom_lookup[int(pack['frame_indices'][i])] = {
			'box': pack['bounding_boxes'][i],
			'lm5': pack['landmarks_5'][i],
			'lm68': pack['landmarks_68'][i],
			'matrix': pack['affine_matrices'][i],
			'score': float(pack['scores'][i]),
			'distance': float(pack['distances'][i]),
			'yaw': float(pack['yaws'][i]),
		}

	if output_path is None:
		output_path = OUTPUT_DIR / f'preview_slice_{int(seconds)}s.mp4'

	stats = run_segment_encode(
		cfg=cfg,
		geom_lookup=geom_lookup,
		start_frame=start_frame,
		end_frame=end_frame,
		output_path=output_path,
		fps_rational=fps_rational,
		fps_float=fps,
		resolution=resolution,
		with_audio=True,
	)

	# Extrapolate exact full-video ETA from measured slice swap FPS
	swap_fps = stats['effective_swap_fps']
	inc_total = shot_list['included_frames']
	if swap_fps > 0:
		est_swap_min = (inc_total / swap_fps) / 60.0
		stats['projected_full_run_minutes'] = round(est_swap_min + 0.5, 1)
	return stats


def run_full_encode(
	cfg: PipelineConfig,
	output_path: Optional[Path] = None,
	chunk_frames: int = 7500,
	resume: bool = True,
) -> Dict:
	"""Step C: Full 28,388-frame single-pass VideoToolbox encode with chunk checkpointing + exact AAC copy."""
	ensure_dirs()
	init_facefusion_state(cfg.source_path, cfg.target_path)
	shot_list = load_shot_list()
	fps = float(shot_list['fps'])
	fps_rational = shot_list['fps_rational']
	resolution = tuple(shot_list['resolution'])
	frame_total = int(shot_list['frame_count'])

	if not GEOMETRY_PACK_PATH.exists():
		print('Geometry pack missing — building A4 smoothed geometry pack first...', flush=True)
		build_geometry_for_ranges(cfg, shot_list['ranges'], fps, frame_total, save_path=GEOMETRY_PACK_PATH)

	geom_lookup = load_geometry_lookup(GEOMETRY_PACK_PATH)

	if output_path is None:
		output_path = OUTPUT_DIR / 'final_swapped.mp4'

	# Build resumable chunk boundaries aligned outside ranges where possible
	chunks_dir = OUTPUT_DIR / 'chunks'
	chunks_dir.mkdir(parents=True, exist_ok=True)
	segments: List[Tuple[int, int]] = []
	cur = 0
	while cur < frame_total:
		nxt = min(frame_total - 1, cur + chunk_frames - 1)
		segments.append((cur, nxt))
		cur = nxt + 1

	checkpoint = {}
	if resume and CHECKPOINT_PATH.exists():
		try:
			checkpoint = json.loads(CHECKPOINT_PATH.read_text())
		except Exception:
			checkpoint = {}

	n_workers = max(1, cfg.workers)
	engines = [FixedPairSwapEngine(cfg) for _ in range(n_workers)]

	t_all = time.perf_counter()
	seg_files: List[Path] = []
	seg_stats = []

	for idx, (s, e) in enumerate(segments):
		seg_path = chunks_dir / f'seg_{idx:03d}_{s}_{e}.mp4'
		seg_files.append(seg_path)
		key = f'{s}_{e}'
		if resume and checkpoint.get(key) == 'done' and seg_path.exists() and seg_path.stat().st_size > 0:
			print(f'Skipping completed chunk {idx+1}/{len(segments)} ({s}..{e})', flush=True)
			continue

		print(f'Running chunk {idx+1}/{len(segments)}: frames {s}..{e}', flush=True)
		st = run_segment_encode(
			cfg=cfg,
			geom_lookup=geom_lookup,
			start_frame=s,
			end_frame=e,
			output_path=seg_path,
			fps_rational=fps_rational,
			fps_float=fps,
			resolution=resolution,
			with_audio=False,
			engines=engines,
		)
		seg_stats.append(st)
		checkpoint[key] = 'done'
		CHECKPOINT_PATH.write_text(json.dumps(checkpoint, indent=2) + '\n')

	# Concatenate video-only segments with stream copy, then mux original AAC audio once
	concat_list = chunks_dir / 'concat.txt'
	concat_list.write_text('\n'.join(f"file '{p.resolve()}'" for p in seg_files) + '\n')
	merged_video = chunks_dir / 'merged_video_only.mp4'
	subprocess.run(
		['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(concat_list), '-c', 'copy', str(merged_video)],
		check=True,
	)
	_mux_audio_copy(merged_video, cfg.target_path, output_path)
	merged_video.unlink(missing_ok=True)

	total_wall = time.perf_counter() - t_all
	return {
		'output_path': str(output_path),
		'frame_total': frame_total,
		'included_frames': shot_list['included_frames'],
		'total_wall_sec': round(total_wall, 2),
		'total_wall_min': round(total_wall / 60.0, 2),
		'chunks': seg_stats,
	}
