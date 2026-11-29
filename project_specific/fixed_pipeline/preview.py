import json
import math
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .config import PipelineConfig, ensure_dirs, init_facefusion_state
from .engine import FixedPairSwapEngine, StageTimers
from .geometry import _detect_reference_face_fast, estimate_yaw_proxy
from .identity import load_identity_pack
from .shot_list import _thumb_dims, extract_frames_single_pass, load_shot_list


def _format_ts(sec: float) -> str:
	m = int(sec // 60)
	s = sec - m * 60
	return f'{m:02d}:{s:05.2f}'


def select_preview_sample_frames(cfg: PipelineConfig, shot_list: Dict, max_samples: int = 24) -> List[Tuple[int, str]]:
	"""Pick representative sample frames: start/mid/end of longest ranges + worst included distance."""
	ranges = shot_list['ranges']
	longest = sorted(ranges, key=lambda r: r['frame_count'], reverse=True)[:7]
	longest.sort(key=lambda r: r['start'])

	samples: List[Tuple[int, str]] = []
	seen = set()

	def add(f: int, label: str):
		if f not in seen:
			seen.add(f)
			samples.append((f, label))

	for r in longest:
		s, e = r['start'], r['end']
		m = (s + e) // 2
		add(s + min(2, max(0, (e - s) // 4)), f"R{r['id']} start")
		add(m, f"R{r['id']} mid")
		add(max(s, e - min(2, max(0, (e - s) // 4))), f"R{r['id']} end")

	if cfg.paths.reference_log.exists():
		included_set = set()
		for r in ranges:
			included_set.update(range(r['start'], r['end'] + 1))
		worst = []
		with cfg.paths.reference_log.open() as fh:
			for line in fh:
				if not line.strip():
					continue
				rec = json.loads(line)
				fn = int(rec['frame_number'])
				d = rec.get('closest_distance')
				if fn in included_set and d is not None and d <= shot_list['distance_threshold']:
					worst.append((d, fn))
		worst.sort(reverse=True)
		for d, fn in worst:
			if len(samples) >= max_samples:
				break
			if all(abs(fn - f0) > 60 for f0, _ in samples):
				add(fn, f'worst d={d:.3f}')

	return samples[:max_samples]


def _make_pair_tile(orig: np.ndarray, swapped: np.ndarray, caption: str, tile_w: int, tile_h: int) -> np.ndarray:
	left = cv2.resize(orig, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
	right = cv2.resize(swapped, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
	pair = np.hstack([left, right])
	cv2.line(pair, (tile_w, 0), (tile_w, tile_h), (255, 255, 255), 1)
	cv2.rectangle(pair, (0, 0), (tile_w * 2 - 1, 24), (15, 15, 15), -1)
	cv2.putText(pair, f'ORIG | SWAP  --  {caption}', (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
	cv2.rectangle(pair, (0, 0), (tile_w * 2 - 1, tile_h - 1), (70, 70, 70), 1)
	return pair


def generate_preview_gate(cfg: PipelineConfig) -> Dict:
	"""Step B: Swap sample frames side-by-side + weight comparison sheet + HTML report (aspect-ratio safe)."""
	p = cfg.paths
	ensure_dirs(p)
	t0 = time.perf_counter()
	init_facefusion_state(cfg.source_path, cfg.target_path, paths=p)
	shot_list = load_shot_list(p)
	_, ref_data, id_meta = load_identity_pack(p)
	ref_emb_norm = ref_data['embedding_norm'].astype(np.float32)

	from facefusion.face_helper import estimate_matrix_by_face_landmark_5

	fps = float(shot_list['fps'])
	frame_total = int(shot_list['frame_count'])
	tw, th = _thumb_dims(shot_list['resolution'], max_w=320, max_h=320)
	samples = select_preview_sample_frames(cfg, shot_list, max_samples=24)
	needed = {f for f, _ in samples}
	frames_map = extract_frames_single_pass(cfg.target_path, needed, frame_total)

	engine = FixedPairSwapEngine(cfg)
	timers = StageTimers()

	tiles = []
	weight_candidates = []
	for f, tag in samples:
		if f not in frames_map:
			continue
		orig = frames_map[f]
		item = _detect_reference_face_fast(orig, ref_emb_norm, cfg.distance_threshold + 0.12)
		if item is None:
			continue
		mat = estimate_matrix_by_face_landmark_5(item['lm5'], 'arcface_128', (128, 128))
		if mat is None:
			continue
		yaw = estimate_yaw_proxy(item['lm5'])
		geom = {
			'box': item['box'],
			'lm5': item['lm5'],
			'lm68': item['lm68'],
			'matrix': mat.astype(np.float32),
			'score': min(item['det_score'], max(0.35, item['lm_score'])),
			'distance': item['distance'],
			'yaw': yaw,
		}
		swapped = engine.swap_frame(orig, geom, timers)
		caption = f"{tag} | f={f} ({_format_ts(f / fps)}) | d={item['distance']:.3f} yaw={yaw:.2f}"
		tiles.append(_make_pair_tile(orig, swapped, caption, tw, th))
		if len(weight_candidates) < 4:
			weight_candidates.append((f, orig, geom, caption))

	if not tiles:
		raise SystemExit('No valid reference face frames found for preview. Check threshold or reference image.')

	cols = 2
	rows = math.ceil(len(tiles) / cols)
	tile_h, tile_w = tiles[0].shape[:2]
	header_h = 44
	canvas = np.full((header_h + rows * tile_h, cols * tile_w, 3), 20, dtype=np.uint8)
	hdr = f"PREVIEW GATE ({cfg.job_name or 'default'}) | {cfg.swapper_model} | w={cfg.swapper_weight:.2f} | LAB L={cfg.luma_match_strength:.2f} ab={cfg.chroma_match_strength:.2f} | xseg={cfg.use_occlusion}"
	cv2.putText(canvas, hdr, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (110, 240, 150), 2, cv2.LINE_AA)
	for i, tile in enumerate(tiles):
		r, c = divmod(i, cols)
		canvas[header_h + r * tile_h:header_h + (r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = tile
	cv2.imwrite(str(p.preview_sheet), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])

	weights_to_test = [0.50, 0.65, 0.80]
	w_rows = []
	cw, ch = _thumb_dims(shot_list['resolution'], max_w=280, max_h=280)
	for f, orig, geom, _ in weight_candidates:
		row_imgs = [cv2.resize(orig, (cw, ch), interpolation=cv2.INTER_AREA)]
		cv2.putText(row_imgs[0], f'ORIGINAL f={f}', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
		for w_val in weights_to_test:
			engine.set_weight(w_val)
			sw = engine.swap_frame(orig, geom)
			img = cv2.resize(sw, (cw, ch), interpolation=cv2.INTER_AREA)
			cv2.putText(img, f'weight={w_val:.2f}', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 240, 150), 1, cv2.LINE_AA)
			row_imgs.append(img)
		w_rows.append(np.hstack(row_imgs))
	if w_rows:
		w_canvas = np.vstack(w_rows)
		cv2.imwrite(str(p.preview_weights), w_canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])

	html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Fixed-Pair Preview Gate — {cfg.job_name or 'default'}</title>
<style>
body {{ font-family: -apple-system, sans-serif; background:#111; color:#eee; margin:24px; }}
img {{ max-width:100%; border:1px solid #333; margin:12px 0; }}
.meta {{ background:#1b1b1b; padding:14px; border-radius:8px; margin-bottom:20px; }}
</style></head><body>
<h1>Fixed-Pair Pipeline — Step B Preview Gate ({cfg.job_name or 'default'})</h1>
<div class="meta">
  <b>Target:</b> {cfg.target_path.name} ({shot_list['resolution'][0]}x{shot_list['resolution'][1]}, {shot_list['duration_sec']}s) |
  <b>Model:</b> {cfg.swapper_model} |
  <b>Source box:</b> {id_meta.get('source_face_box_size')} |
  <b>Included:</b> {shot_list['included_frames']} / {shot_list['frame_count']} ({shot_list['included_ratio']*100:.1f}%, {shot_list['range_count']} ranges at d&lt;={shot_list['distance_threshold']}) |
  <b>CoreML:</b> {cfg.compute_units} | <b>xseg:</b> {cfg.use_occlusion} | <b>weight:</b> {cfg.swapper_weight} | <b>LAB:</b> L={cfg.luma_match_strength}, ab={cfg.chroma_match_strength}
</div>
<h2>1. Side-by-Side Sample Frames (Original | Swapped)</h2>
<img src="{p.preview_sheet.name}" />
<h2>2. Weight Calibration (Original | 0.50 | 0.65 | 0.80)</h2>
<img src="{p.preview_weights.name}" />
<h2>3. Presence Contact Sheet (Included vs Excluded Ranges)</h2>
<img src="{p.contact_sheet.name}" />
</body></html>
"""
	p.preview_html.write_text(html)
	wall = time.perf_counter() - t0
	stats = timers.summary(wall)
	stats['preview_sheet'] = str(p.preview_sheet)
	stats['preview_weights'] = str(p.preview_weights)
	stats['preview_html'] = str(p.preview_html)
	stats['swapper_providers'] = engine.swapper_providers
	print(f'Wrote preview sheet ({len(tiles)} pairs): {p.preview_sheet} in {wall:.2f}s', flush=True)
	return stats
