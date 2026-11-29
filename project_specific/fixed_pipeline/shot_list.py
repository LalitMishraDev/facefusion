import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from .config import (
	JobPaths,
	PipelineConfig,
	ensure_dirs,
	init_facefusion_state,
	resolve_job_paths,
)


def _contiguous_ranges(frames: List[int]) -> List[Tuple[int, int]]:
	if not frames:
		return []
	ranges = []
	start = prev = frames[0]
	for f in frames[1:]:
		if f == prev + 1:
			prev = f
		else:
			ranges.append((start, prev))
			start = prev = f
	ranges.append((start, prev))
	return ranges


def build_bridged_ranges(
	matched_frames: List[int],
	frame_total: int,
	max_gap: int = 8,
	expand: int = 2,
) -> List[Tuple[int, int]]:
	raw = _contiguous_ranges(sorted(matched_frames))
	if not raw:
		return []
	merged = [list(raw[0])]
	for s, e in raw[1:]:
		if s - merged[-1][1] - 1 <= max_gap:
			merged[-1][1] = e
		else:
			merged.append([s, e])
	if expand > 0:
		expanded = []
		max_idx = max(0, frame_total - 1)
		for s, e in merged:
			ns = max(0, s - expand)
			ne = min(max_idx, e + expand)
			if expanded and ns <= expanded[-1][1] + 1:
				expanded[-1][1] = max(expanded[-1][1], ne)
			else:
				expanded.append([ns, ne])
		return [(r[0], r[1]) for r in expanded]
	return [(r[0], r[1]) for r in merged]


def build_shot_list(cfg: PipelineConfig, log_path: Optional[Path] = None) -> Dict:
	"""Step A3: Build shot_list.json from the job's per-frame presence log."""
	p = cfg.paths
	ensure_dirs(p)
	actual_log = log_path or p.reference_log
	if not actual_log.exists():
		raise SystemExit(f'Missing presence log {actual_log}. Run `fixed_pipeline.py scan` first.')

	init_facefusion_state(cfg.source_path, cfg.target_path, paths=p)
	from facefusion.ffprobe import extract_static_video_metadata, probe_video_entries

	meta = extract_static_video_metadata(str(cfg.target_path))
	entries = probe_video_entries(str(cfg.target_path), ['nb_frames', 'r_frame_rate'])
	nb_frames_str = entries.get('nb_frames', '')
	frame_total = int(nb_frames_str) if nb_frames_str.isdigit() else int(meta['frame_total'])
	fps = float(meta['fps'])
	fps_rational = entries.get('r_frame_rate', f'{fps:.3f}')

	records = []
	matched = []
	with actual_log.open() as fh:
		for line in fh:
			if not line.strip():
				continue
			rec = json.loads(line)
			records.append(rec)
			d = rec.get('closest_distance')
			if d is not None and d <= cfg.distance_threshold:
				matched.append(int(rec['frame_number']))

	actual_total = min(frame_total, len(records))
	ranges = build_bridged_ranges(matched, actual_total, max_gap=cfg.bridge_gap, expand=cfg.expand_frames)

	rec_by_frame = {int(r['frame_number']): r for r in records}
	range_dicts = []
	included_total = 0
	for idx, (s, e) in enumerate(ranges):
		dists = [
			rec_by_frame[f]['closest_distance']
			for f in range(s, e + 1)
			if f in rec_by_frame and rec_by_frame[f].get('closest_distance') is not None
		]
		count = e - s + 1
		included_total += count
		range_dicts.append({
			'id': idx,
			'start': s,
			'end': e,
			'frame_count': count,
			'start_sec': round(s / fps, 3),
			'end_sec': round(e / fps, 3),
			'min_distance': round(min(dists), 4) if dists else None,
			'median_distance': round(float(np.median(dists)), 4) if dists else None,
			'max_distance': round(max(dists), 4) if dists else None,
			'reason': 'reference',
		})

	shot_list = {
		'job_name': cfg.job_name or 'default',
		'target_path': str(cfg.target_path),
		'fps_rational': fps_rational,
		'fps': fps,
		'resolution': list(meta['resolution']),
		'frame_count': actual_total,
		'duration_sec': round(actual_total / fps, 3),
		'distance_threshold': cfg.distance_threshold,
		'bridge_gap': cfg.bridge_gap,
		'expand_frames': cfg.expand_frames,
		'raw_matched_frames': len(matched),
		'included_frames': included_total,
		'excluded_frames': actual_total - included_total,
		'included_ratio': round(included_total / max(1, actual_total), 4),
		'range_count': len(range_dicts),
		'ranges': range_dicts,
	}
	p.shot_list.write_text(json.dumps(shot_list, indent=2) + '\n')
	return shot_list


def load_shot_list(paths: Optional[JobPaths] = None) -> Dict:
	p = paths or resolve_job_paths(None)
	return json.loads(p.shot_list.read_text())


def extract_frames_single_pass(target_path: Path, needed_frames: Set[int], frame_total: int) -> Dict[int, np.ndarray]:
	"""Extract a sparse set of exact frame numbers in a single sequential FFmpeg pass."""
	if not needed_frames:
		return {}
	from facefusion import video_manager

	max_needed = min(max(needed_frames), frame_total - 1)
	reader = video_manager.get_reader(str(target_path), f'sparse_extract_{target_path.stem}')
	extracted: Dict[int, np.ndarray] = {}
	try:
		for f in range(max_needed + 1):
			frame = video_manager.read_video_frame(reader)
			if frame is None:
				break
			if f in needed_frames:
				extracted[f] = frame
	finally:
		video_manager.close_video_reader(reader)
	return extracted


def _format_ts(sec: float) -> str:
	m = int(sec // 60)
	s = sec - m * 60
	return f'{m:02d}:{s:05.2f}'


def _thumb_dims(resolution: List[int], max_w: int = 240, max_h: int = 240) -> Tuple[int, int]:
	w, h = int(resolution[0]), int(resolution[1])
	scale = min(max_w / max(1, w), max_h / max(1, h))
	return max(80, int(round(w * scale))), max(80, int(round(h * scale)))


def _make_tile(frame: np.ndarray, label_top: str, label_bot: str, border_bgr: Tuple[int, int, int], thumb_w: int, thumb_h: int) -> np.ndarray:
	img = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
	cv2.rectangle(img, (0, 0), (thumb_w - 1, thumb_h - 1), border_bgr, 3)
	cv2.rectangle(img, (3, 3), (thumb_w - 4, 22), (0, 0, 0), -1)
	cv2.rectangle(img, (3, thumb_h - 22), (thumb_w - 4, thumb_h - 4), (0, 0, 0), -1)
	cv2.putText(img, label_top, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
	cv2.putText(img, label_bot, (6, thumb_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, border_bgr, 1, cv2.LINE_AA)
	return img


def _make_grid(tiles: List[np.ndarray], title: str, cols: int = 6, fallback_w: int = 240) -> np.ndarray:
	if not tiles:
		return np.zeros((80, cols * fallback_w, 3), dtype=np.uint8)
	th, tw = tiles[0].shape[:2]
	rows = math.ceil(len(tiles) / cols)
	header_h = 36
	canvas = np.full((header_h + rows * th, cols * tw, 3), 24, dtype=np.uint8)
	cv2.putText(canvas, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2, cv2.LINE_AA)
	for i, tile in enumerate(tiles):
		r, c = divmod(i, cols)
		y0 = header_h + r * th
		x0 = c * tw
		canvas[y0:y0 + th, x0:x0 + tw] = tile
	return canvas


def generate_contact_sheet(cfg: PipelineConfig, shot_list: Dict, log_path: Optional[Path] = None) -> Path:
	"""Step A3 visual check: included ranges + excluded samples (aspect-ratio safe for any video)."""
	p = cfg.paths
	t0 = time.perf_counter()
	init_facefusion_state(cfg.source_path, cfg.target_path, paths=p)
	actual_log = log_path or p.reference_log

	fps = float(shot_list['fps'])
	frame_total = int(shot_list['frame_count'])
	ranges = shot_list['ranges']
	tw, th = _thumb_dims(shot_list['resolution'], max_w=240, max_h=240)

	rec_by_frame = {}
	with actual_log.open() as fh:
		for line in fh:
			if line.strip():
				r = json.loads(line)
				rec_by_frame[int(r['frame_number'])] = r

	longest = sorted(ranges, key=lambda r: r['frame_count'], reverse=True)[:16]
	longest.sort(key=lambda r: r['start'])
	inc_samples: List[Tuple[int, str]] = []
	for r in longest:
		s, e = r['start'], r['end']
		m = (s + e) // 2
		inc_samples.append((s, f"R{r['id']} start"))
		if m != s and m != e:
			inc_samples.append((m, f"R{r['id']} mid"))
		if e != s:
			inc_samples.append((e, f"R{r['id']} end"))

	included_set = set()
	for r in ranges:
		included_set.update(range(r['start'], r['end'] + 1))

	step = max(1, int(round(fps * max(5.0, (frame_total / max(fps, 1.0)) / 36.0))))
	exc_samples: List[int] = []
	for f in range(0, frame_total, step):
		if f not in included_set:
			exc_samples.append(f)
		else:
			for off in range(1, max(2, step // 2), max(1, step // 10)):
				if f + off < frame_total and (f + off) not in included_set:
					exc_samples.append(f + off)
					break
	exc_samples = exc_samples[:36]

	needed = {f for f, _ in inc_samples} | set(exc_samples)
	frames_map = extract_frames_single_pass(cfg.target_path, needed, frame_total)

	inc_tiles = []
	for f, tag in inc_samples:
		if f not in frames_map:
			continue
		rec = rec_by_frame.get(f, {})
		d = rec.get('closest_distance')
		d_str = f'd={d:.3f}' if d is not None else 'no-face'
		inc_tiles.append(_make_tile(
			frames_map[f],
			f'{tag} | f={f} ({_format_ts(f / fps)})',
			f'INCLUDED | {d_str} | n={rec.get("detected_face_total", 0)}',
			(60, 200, 90),
			tw, th,
		))

	exc_tiles = []
	for f in exc_samples:
		if f not in frames_map:
			continue
		rec = rec_by_frame.get(f, {})
		d = rec.get('closest_distance')
		d_str = f'd={d:.3f}' if d is not None else 'no-face'
		border = (0, 165, 255) if (d is not None and d <= cfg.distance_threshold + 0.08) else (80, 90, 230)
		exc_tiles.append(_make_tile(
			frames_map[f],
			f'f={f} ({_format_ts(f / fps)})',
			f'EXCLUDED | {d_str} | n={rec.get("detected_face_total", 0)}',
			border,
			tw, th,
		))

	g1 = _make_grid(inc_tiles, f'INCLUDED RANGES (thresh<={cfg.distance_threshold:.2f}, {shot_list["included_frames"]}/{frame_total} frames = {shot_list["included_ratio"]*100:.1f}%, {shot_list["range_count"]} ranges)', cols=6, fallback_w=tw)
	g2 = _make_grid(exc_tiles, f'EXCLUDED SAMPLES (amber border = near threshold {cfg.distance_threshold:.2f}-{cfg.distance_threshold+0.08:.2f})', cols=6, fallback_w=tw)

	sheet = np.vstack([g1, g2])
	cv2.imwrite(str(p.contact_sheet), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
	print(f'Wrote contact sheet: {p.contact_sheet} ({sheet.shape[1]}x{sheet.shape[0]}) in {time.perf_counter()-t0:.2f}s')
	return p.contact_sheet
