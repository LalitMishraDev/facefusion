import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
	GEOMETRY_PACK_PATH,
	PipelineConfig,
	ensure_dirs,
	init_facefusion_state,
)
from .identity import load_identity_pack


class OneEuroFilter:
	"""Per-element One-Euro low-pass filter for smooth, responsive landmark tracking (FR-7)."""

	def __init__(self, freq: float, min_cutoff: float = 1.2, beta: float = 0.02, d_cutoff: float = 1.0):
		self.freq = freq
		self.min_cutoff = min_cutoff
		self.beta = beta
		self.d_cutoff = d_cutoff
		self.x_prev: Optional[np.ndarray] = None
		self.dx_prev: Optional[np.ndarray] = None

	@staticmethod
	def _alpha(cutoff: np.ndarray, freq: float) -> np.ndarray:
		tau = 1.0 / (2.0 * math.pi * cutoff)
		te = 1.0 / freq
		return 1.0 / (1.0 + tau / te)

	def __call__(self, x: np.ndarray) -> np.ndarray:
		if self.x_prev is None:
			self.x_prev = x.copy()
			self.dx_prev = np.zeros_like(x)
			return x.copy()

		dx = (x - self.x_prev) * self.freq
		a_d = self._alpha(np.full_like(x, self.d_cutoff), self.freq)
		dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

		cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
		a = self._alpha(cutoff, self.freq)
		x_hat = a * x + (1.0 - a) * self.x_prev

		self.x_prev = x_hat
		self.dx_prev = dx_hat
		return x_hat


def zero_phase_one_euro(seq: np.ndarray, fps: float, min_cutoff: float = 1.2, beta: float = 0.02, d_cutoff: float = 1.0) -> np.ndarray:
	"""Forward-backward One-Euro smoothing inside a single shot range (zero temporal lag)."""
	n = len(seq)
	if n <= 2:
		return seq.copy()

	fwd = np.empty_like(seq, dtype=np.float32)
	f1 = OneEuroFilter(fps, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
	for i in range(n):
		fwd[i] = f1(seq[i])

	bwd = np.empty_like(seq, dtype=np.float32)
	f2 = OneEuroFilter(fps, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
	for i in range(n - 1, -1, -1):
		bwd[i] = f2(seq[i])

	return 0.5 * (fwd + bwd)


def reject_multi_frame_spikes(
	lm5: np.ndarray,
	lm68: np.ndarray,
	boxes: np.ndarray,
	max_spike_len: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Replace 1..3-frame jumps (e.g., snapping to a second person) with linear interpolation from stable anchors (FR-7.2)."""
	n = len(lm5)
	if n < 3:
		return lm5, lm68, boxes
	lm5 = lm5.copy()
	lm68 = lm68.copy()
	boxes = boxes.copy()

	i = 1
	while i < n - 1:
		prev_c = 0.5 * (boxes[i - 1, :2] + boxes[i - 1, 2:])
		prev_w = max(1.0, float(boxes[i - 1, 2] - boxes[i - 1, 0]))
		curr_c = 0.5 * (boxes[i, :2] + boxes[i, 2:])
		curr_w = max(1.0, float(boxes[i, 2] - boxes[i, 0]))

		jump = float(np.linalg.norm(curr_c - prev_c)) / prev_w
		scale_jump = abs(curr_w - prev_w) / prev_w
		if jump > 0.14 or scale_jump > 0.18:
			# Look ahead 1..max_spike_len frames to see if the track snaps right back to prev_c
			rejoined = None
			for k in range(1, max_spike_len + 1):
				j = i + k
				if j >= n:
					break
				next_c = 0.5 * (boxes[j, :2] + boxes[j, 2:])
				next_w = max(1.0, float(boxes[j, 2] - boxes[j, 0]))
				anchor_motion = float(np.linalg.norm(next_c - prev_c)) / prev_w
				anchor_scale = abs(next_w - prev_w) / prev_w
				if anchor_motion < 0.18 * k and anchor_scale < 0.20:
					rejoined = j
					break
			if rejoined is not None:
				span = float(rejoined - (i - 1))
				for m in range(i, rejoined):
					t = (m - (i - 1)) / span
					lm5[m] = (1.0 - t) * lm5[i - 1] + t * lm5[rejoined]
					lm68[m] = (1.0 - t) * lm68[i - 1] + t * lm68[rejoined]
					boxes[m] = (1.0 - t) * boxes[i - 1] + t * boxes[rejoined]
				i = rejoined + 1
				continue
		i += 1

	return lm5, lm68, boxes


def reject_single_frame_spikes(lm5: np.ndarray, lm68: np.ndarray, boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Backward-compatible wrapper using multi-frame spike rejection."""
	return reject_multi_frame_spikes(lm5, lm68, boxes, max_spike_len=3)


def split_on_box_cuts(boxes: np.ndarray, jump_ratio: float = 0.25) -> List[Tuple[int, int]]:
	"""Split a range into sub-segments whenever bounding box jumps > jump_ratio * face_width (cut boundary)."""
	n = len(boxes)
	if n == 0:
		return []
	segs = []
	start = 0
	for i in range(1, n):
		w = max(1.0, 0.5 * ((boxes[i - 1, 2] - boxes[i - 1, 0]) + (boxes[i, 2] - boxes[i, 0])))
		c_prev = 0.5 * (boxes[i - 1, :2] + boxes[i - 1, 2:])
		c_curr = 0.5 * (boxes[i, :2] + boxes[i, 2:])
		if float(np.linalg.norm(c_curr - c_prev)) / w > jump_ratio:
			segs.append((start, i))
			start = i
	segs.append((start, n))
	return segs


def estimate_yaw_proxy(lm5: np.ndarray) -> float:
	"""Fast normalized yaw asymmetry proxy from 5-point landmarks (0=frontal, >0.45=strong profile)."""
	left_eye, right_eye, nose = lm5[0], lm5[1], lm5[2]
	eye_vec = right_eye - left_eye
	eye_dist = max(1.0, float(np.linalg.norm(eye_vec)))
	eye_mid = 0.5 * (left_eye + right_eye)
	horiz_offset = float(np.dot(nose - eye_mid, eye_vec / eye_dist))
	return abs(horiz_offset) / (0.5 * eye_dist)


def _detect_reference_face_fast(
	vision_frame: np.ndarray,
	ref_embedding_norm: np.ndarray,
	max_distance: float,
	prev_box: Optional[np.ndarray] = None,
) -> Optional[Dict]:
	"""Detect faces using yolo_face + 2dfan4 + arcface (skipping fairface classifier) and pick reference."""
	from facefusion import state_manager
	from facefusion.face_detector import detect_faces
	from facefusion.face_helper import apply_nms, convert_to_face_landmark_5, estimate_face_angle, get_nms_threshold
	from facefusion.face_landmarker import detect_face_landmark, estimate_face_landmark_68_5
	from facefusion.face_recognizer import calculate_face_embedding

	boxes, scores, lm5s = detect_faces(vision_frame)
	if len(boxes) == 0:
		return None
	nms_thresh = get_nms_threshold(state_manager.get_item('face_detector_model'), [0])
	keep = apply_nms(boxes, scores, state_manager.get_item('face_detector_score'), nms_thresh)
	if len(keep) == 0:
		return None

	best = None
	best_cost = 999.0
	for idx in keep:
		box = np.asarray(boxes[idx], dtype=np.float32)
		det_score = float(scores[idx])
		lm5 = np.asarray(lm5s[idx], dtype=np.float32)
		lm68_5 = estimate_face_landmark_68_5(lm5)
		angle = estimate_face_angle(lm68_5)
		lm68, lm_score = detect_face_landmark(vision_frame, box, angle)
		# Use FaceFusion's standard face_landmarker_score (0.50) to reject noisy low-confidence 2dfan4 predictions
		if lm_score > state_manager.get_item('face_landmarker_score'):
			lm5_68 = convert_to_face_landmark_5(lm68)
		else:
			lm5_68 = lm5
			lm68 = lm68_5

		_, emb_norm = calculate_face_embedding(vision_frame, lm5_68)
		raw_dist = float(1.0 - np.dot(emb_norm, ref_embedding_norm))
		dist = float(np.interp(raw_dist, [0.0, 2.0], [0.0, 1.0]))

		# Spatial continuity penalty prevents jumping 100px to a second person in frame
		spatial_pen = 0.0
		if prev_box is not None:
			pw = max(1.0, float(prev_box[2] - prev_box[0]))
			c1 = 0.5 * (prev_box[:2] + prev_box[2:])
			c2 = 0.5 * (box[:2] + box[2:])
			rel_shift = float(np.linalg.norm(c2 - c1)) / pw
			if rel_shift > 0.30:
				spatial_pen = min(0.25, (rel_shift - 0.30) * 0.25)

		cost = dist + spatial_pen
		if dist <= max_distance and cost < best_cost:
			best_cost = cost
			best = {
				'box': box,
				'lm5': np.asarray(lm5_68, dtype=np.float32),
				'lm68': np.asarray(lm68, dtype=np.float32),
				'det_score': det_score,
				'lm_score': float(lm_score),
				'distance': dist,
			}

	return best


def smooth_range_geometry(
	raw_items: List[Optional[Dict]],
	fps: float,
	cfg: PipelineConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""Trim undetected edges (no ghost clamping), interpolate only tiny low-motion gaps, reject spikes BEFORE cuts, and One-Euro smooth."""
	from facefusion.face_helper import estimate_matrix_by_face_landmark_5

	n = len(raw_items)
	valid_idx = [i for i, item in enumerate(raw_items) if item is not None]
	if not valid_idx:
		return (
			np.zeros((0,), np.int32),
			np.zeros((0, 4), np.float32),
			np.zeros((0, 5, 2), np.float32),
			np.zeros((0, 68, 2), np.float32),
			np.zeros((0, 2, 3), np.float32),
			np.zeros((0,), np.float32),
			np.zeros((0,), np.float32),
		)

	# Build valid-only sub-runs: NEVER clamp leading/trailing undetected frames,
	# and only interpolate internal gaps <= 4 frames where face moved < 15% width (prevents ghost faces!)
	keep_mask = np.zeros((n,), dtype=bool)
	boxes = np.zeros((n, 4), dtype=np.float32)
	lm5 = np.zeros((n, 5, 2), dtype=np.float32)
	lm68 = np.zeros((n, 68, 2), dtype=np.float32)
	scores = np.zeros((n,), dtype=np.float32)
	dists = np.full((n,), 1.0, dtype=np.float32)

	for i in valid_idx:
		item = raw_items[i]
		keep_mask[i] = True
		boxes[i] = item['box']
		lm5[i] = item['lm5']
		lm68[i] = item['lm68']
		scores[i] = min(item['det_score'], max(0.35, item['lm_score']))
		dists[i] = item['distance']

	for a, b in zip(valid_idx[:-1], valid_idx[1:]):
		gap = b - a - 1
		if 1 <= gap <= 4:
			w = max(1.0, 0.5 * ((boxes[a, 2] - boxes[a, 0]) + (boxes[b, 2] - boxes[b, 0])))
			ca = 0.5 * (boxes[a, :2] + boxes[a, 2:])
			cb = 0.5 * (boxes[b, :2] + boxes[b, 2:])
			if float(np.linalg.norm(cb - ca)) / w < 0.15:
				span = float(b - a)
				for i in range(a + 1, b):
					t = (i - a) / span
					keep_mask[i] = True
					boxes[i] = (1.0 - t) * boxes[a] + t * boxes[b]
					lm5[i] = (1.0 - t) * lm5[a] + t * lm5[b]
					lm68[i] = (1.0 - t) * lm68[a] + t * lm68[b]
					scores[i] = (1.0 - t) * scores[a] + t * scores[b]
					dists[i] = (1.0 - t) * dists[a] + t * dists[b]

	# Process each contiguous kept sub-run independently
	kept_offsets: List[np.ndarray] = []
	kept_boxes: List[np.ndarray] = []
	kept_lm5: List[np.ndarray] = []
	kept_lm68: List[np.ndarray] = []
	kept_mats: List[np.ndarray] = []
	kept_scores: List[np.ndarray] = []
	kept_dists: List[np.ndarray] = []

	i = 0
	while i < n:
		if not keep_mask[i]:
			i += 1
			continue
		j = i
		while j < n and keep_mask[j]:
			j += 1

		sub_box = boxes[i:j].copy()
		sub_lm5 = lm5[i:j].copy()
		sub_lm68 = lm68[i:j].copy()
		sub_scores = scores[i:j].copy()
		sub_dists = dists[i:j].copy()

		# 1. Reject 1..3-frame jumps (e.g. snapping to a second person) BEFORE splitting on cuts!
		sub_lm5, sub_lm68, sub_box = reject_multi_frame_spikes(sub_lm5, sub_lm68, sub_box, max_spike_len=3)

		# 2. Split on true camera cuts, then zero-phase One-Euro smooth each cut segment
		segments = split_on_box_cuts(sub_box, jump_ratio=cfg.cut_jump_ratio)
		for s, e in segments:
			sub_lm5[s:e] = zero_phase_one_euro(sub_lm5[s:e], fps, cfg.one_euro_min_cutoff, cfg.one_euro_beta, cfg.one_euro_d_cutoff)
			sub_lm68[s:e] = zero_phase_one_euro(sub_lm68[s:e], fps, cfg.one_euro_min_cutoff, cfg.one_euro_beta, cfg.one_euro_d_cutoff)
			sub_box[s:e] = zero_phase_one_euro(sub_box[s:e], fps, cfg.one_euro_min_cutoff, cfg.one_euro_beta, cfg.one_euro_d_cutoff)

		sub_mats = np.zeros((j - i, 2, 3), dtype=np.float32)
		for k in range(j - i):
			mat = estimate_matrix_by_face_landmark_5(sub_lm5[k], 'arcface_128', (128, 128))
			if mat is None:
				mat = sub_mats[k - 1] if k > 0 else np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
			sub_mats[k] = mat.astype(np.float32)

		kept_offsets.append(np.arange(i, j, dtype=np.int32))
		kept_boxes.append(sub_box)
		kept_lm5.append(sub_lm5)
		kept_lm68.append(sub_lm68)
		kept_mats.append(sub_mats)
		kept_scores.append(sub_scores)
		kept_dists.append(sub_dists)
		i = j

	if not kept_offsets:
		return (
			np.zeros((0,), np.int32),
			np.zeros((0, 4), np.float32),
			np.zeros((0, 5, 2), np.float32),
			np.zeros((0, 68, 2), np.float32),
			np.zeros((0, 2, 3), np.float32),
			np.zeros((0,), np.float32),
			np.zeros((0,), np.float32),
		)

	return (
		np.concatenate(kept_offsets),
		np.concatenate(kept_boxes),
		np.concatenate(kept_lm5),
		np.concatenate(kept_lm68),
		np.concatenate(kept_mats),
		np.concatenate(kept_scores),
		np.concatenate(kept_dists),
	)


def build_geometry_for_ranges(
	cfg: PipelineConfig,
	ranges: List[Dict],
	fps: float,
	frame_total: int,
	save_path='DEFAULT',
) -> Dict[str, np.ndarray]:
	"""Step A4: Extract & temporally smooth geometry strictly for the included shot-list ranges."""
	p = cfg.paths
	ensure_dirs(p)
	if save_path == 'DEFAULT':
		save_path = p.geometry_pack
	t0 = time.perf_counter()
	init_facefusion_state(cfg.source_path, cfg.target_path, paths=p)
	_, ref_data, _ = load_identity_pack(p)
	ref_emb_norm = ref_data['embedding_norm'].astype(np.float32)

	from facefusion import face_detector, face_landmarker, face_recognizer, video_manager
	for mod in (face_detector, face_landmarker, face_recognizer):
		if not mod.pre_check():
			raise SystemExit(f'Model pre_check failed for {mod.__name__}')

	sorted_ranges = sorted(ranges, key=lambda r: r['start'])
	if not sorted_ranges:
		raise SystemExit('No ranges provided to build_geometry_for_ranges')

	max_frame = min(sorted_ranges[-1]['end'], frame_total - 1)
	total_included = sum(min(r['end'], frame_total - 1) - r['start'] + 1 for r in sorted_ranges)

	all_frame_indices: List[np.ndarray] = []
	all_boxes: List[np.ndarray] = []
	all_lm5: List[np.ndarray] = []
	all_lm68: List[np.ndarray] = []
	all_matrices: List[np.ndarray] = []
	all_scores: List[np.ndarray] = []
	all_dists: List[np.ndarray] = []
	all_yaws: List[np.ndarray] = []

	reader = video_manager.get_reader(str(cfg.target_path), 'geometry_pack')
	cur_range_idx = 0
	raw_buf: List[Optional[Dict]] = []
	prev_box: Optional[np.ndarray] = None
	processed = 0

	try:
		for f in range(max_frame + 1):
			frame = video_manager.read_video_frame(reader)
			if frame is None:
				break
			while cur_range_idx < len(sorted_ranges) and f > sorted_ranges[cur_range_idx]['end']:
				cur_range_idx += 1
			if cur_range_idx >= len(sorted_ranges):
				break

			r = sorted_ranges[cur_range_idx]
			if f < r['start']:
				continue

			item = _detect_reference_face_fast(frame, ref_emb_norm, cfg.distance_threshold + 0.08, prev_box)
			if item is not None:
				prev_box = item['box']
			raw_buf.append(item)
			processed += 1

			if processed % 500 == 0:
				dt = time.perf_counter() - t0
				print(f'  A4 geometry: {processed}/{total_included} included frames ({processed/dt:.1f} fps, {dt:.1f}s)', flush=True)

			if f == min(r['end'], frame_total - 1):
				offsets, boxes, lm5, lm68, mats, scores, dists = smooth_range_geometry(raw_buf, fps, cfg)
				if len(offsets) > 0:
					f_arr = (r['start'] + offsets).astype(np.int32)
					yaws = np.array([estimate_yaw_proxy(p) for p in lm5], dtype=np.float32)
					all_frame_indices.append(f_arr)
					all_boxes.append(boxes)
					all_lm5.append(lm5)
					all_lm68.append(lm68)
					all_matrices.append(mats)
					all_scores.append(scores)
					all_dists.append(dists)
					all_yaws.append(yaws)
				raw_buf = []
				prev_box = None
				cur_range_idx += 1
	finally:
		video_manager.close_video_reader(reader)

	pack = {
		'frame_indices': np.concatenate(all_frame_indices) if all_frame_indices else np.zeros((0,), np.int32),
		'bounding_boxes': np.concatenate(all_boxes) if all_boxes else np.zeros((0, 4), np.float32),
		'landmarks_5': np.concatenate(all_lm5) if all_lm5 else np.zeros((0, 5, 2), np.float32),
		'landmarks_68': np.concatenate(all_lm68) if all_lm68 else np.zeros((0, 68, 2), np.float32),
		'affine_matrices': np.concatenate(all_matrices) if all_matrices else np.zeros((0, 2, 3), np.float32),
		'scores': np.concatenate(all_scores) if all_scores else np.zeros((0,), np.float32),
		'distances': np.concatenate(all_dists) if all_dists else np.zeros((0,), np.float32),
		'yaws': np.concatenate(all_yaws) if all_yaws else np.zeros((0,), np.float32),
	}
	if save_path is not None:
		np.savez_compressed(save_path, **pack)
		dt = time.perf_counter() - t0
		print(f'Saved geometry pack: {save_path} ({len(pack["frame_indices"])} frames) in {dt:.1f}s ({len(pack["frame_indices"])/max(dt, 1e-3):.1f} fps)', flush=True)
	return pack


def load_geometry_lookup(pack_path=GEOMETRY_PACK_PATH) -> Dict[int, Dict]:
	data = np.load(pack_path)
	f_idx = data['frame_indices']
	boxes = data['bounding_boxes']
	lm5 = data['landmarks_5']
	lm68 = data['landmarks_68']
	mats = data['affine_matrices']
	scores = data['scores']
	dists = data['distances']
	yaws = data['yaws']
	lookup = {}
	for i in range(len(f_idx)):
		lookup[int(f_idx[i])] = {
			'box': boxes[i],
			'lm5': lm5[i],
			'lm68': lm68[i],
			'matrix': mats[i],
			'score': float(scores[i]),
			'distance': float(dists[i]),
			'yaw': float(yaws[i]),
		}
	return lookup
