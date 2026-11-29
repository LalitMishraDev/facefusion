import json
import time
from typing import Dict

import numpy as np

from .config import PipelineConfig, ensure_dirs, init_facefusion_state
from .identity import build_identity_pack, load_identity_pack
from .shot_list import build_bridged_ranges


def _completed_frames(log_path) -> int:
	if not log_path.exists():
		return 0
	with log_path.open() as fh:
		return sum(1 for line in fh if line.strip())


def run_presence_scan(cfg: PipelineConfig, force: bool = False) -> Dict:
	"""Step A2: Resumable full-video presence scan for any target video & reference image (skips fairface classifier)."""
	p = cfg.paths
	ensure_dirs(p)
	if force and p.reference_log.exists():
		p.reference_log.unlink()

	build_identity_pack(cfg, force=False)
	_, ref_data, _ = load_identity_pack(p)
	ref_emb_norm = ref_data['embedding_norm'].astype(np.float32)

	init_facefusion_state(cfg.source_path, cfg.target_path, paths=p)
	from facefusion import face_detector, face_landmarker, face_recognizer, state_manager, video_manager
	from facefusion.face_detector import detect_faces
	from facefusion.face_helper import apply_nms, convert_to_face_landmark_5, estimate_face_angle, get_nms_threshold
	from facefusion.face_landmarker import detect_face_landmark, estimate_face_landmark_68_5
	from facefusion.face_recognizer import calculate_face_embedding
	from facefusion.ffprobe import extract_static_video_metadata, probe_video_entries

	for mod in (face_detector, face_landmarker, face_recognizer):
		if not mod.pre_check():
			raise SystemExit(f'Model pre_check failed for {mod.__name__}')

	metadata = extract_static_video_metadata(str(cfg.target_path))
	entries = probe_video_entries(str(cfg.target_path), ['nb_frames'])
	nb_frames_str = entries.get('nb_frames', '')
	frame_total = int(nb_frames_str) if nb_frames_str.isdigit() else int(metadata['frame_total'])
	fps = float(metadata['fps'])
	det_score_thresh = state_manager.get_item('face_detector_score')
	lm_score_thresh = state_manager.get_item('face_landmarker_score')
	nms_thresh = get_nms_threshold(state_manager.get_item('face_detector_model'), [0])

	start_frame = _completed_frames(p.reference_log)
	if start_frame > frame_total:
		raise SystemExit(f'Log {p.reference_log} has {start_frame} rows > target frame_total {frame_total}')

	started = time.perf_counter()
	if start_frame < frame_total:
		reader = video_manager.get_reader(str(cfg.target_path), f'scan_{cfg.job_name or "default"}')
		if start_frame > 0:
			video_manager.drain_video_reader(reader, start_frame)

		log_handle = p.reference_log.open('a')
		try:
			for frame_number in range(start_frame, frame_total):
				vision_frame = video_manager.read_video_frame(reader)
				if vision_frame is None:
					if frame_number >= frame_total - 2:
						frame_total = frame_number
						break
					raise SystemExit(f'Reader stopped unexpectedly at frame {frame_number}')

				boxes, scores, lm5s = detect_faces(vision_frame)
				distances = []
				selected_total = 0
				if len(boxes) > 0:
					keep = apply_nms(boxes, scores, det_score_thresh, nms_thresh)
					for idx in keep:
						box = np.asarray(boxes[idx], dtype=np.float32)
						lm5 = np.asarray(lm5s[idx], dtype=np.float32)
						lm68_5 = estimate_face_landmark_68_5(lm5)
						angle = estimate_face_angle(lm68_5)
						lm68, lm_score = detect_face_landmark(vision_frame, box, angle)
						lm5_use = convert_to_face_landmark_5(lm68) if lm_score > lm_score_thresh else lm5
						_, emb_norm = calculate_face_embedding(vision_frame, lm5_use)
						raw_dist = float(1.0 - np.dot(emb_norm, ref_emb_norm))
						dist = float(np.interp(raw_dist, [0.0, 2.0], [0.0, 1.0]))
						distances.append(dist)
						if dist <= cfg.distance_threshold:
							selected_total += 1

				record = {
					'frame_number': frame_number,
					'time_sec': frame_number / fps,
					'detected_face_total': len(distances),
					'selected_face_total': selected_total,
					'closest_distance': min(distances) if distances else None,
				}
				log_handle.write(json.dumps(record) + '\n')
				if frame_number % 200 == 0:
					log_handle.flush()
					dt = time.perf_counter() - started
					done = frame_number - start_frame + 1
					print(json.dumps({
						'job': cfg.job_name or 'default',
						'frame_number': frame_number,
						'frame_total': frame_total,
						'fps': round(done / max(dt, 1e-3), 1),
						'elapsed_sec': round(dt, 1),
					}), flush=True)
		finally:
			log_handle.flush()
			log_handle.close()
			video_manager.close_video_reader(reader)

	# Summarize results
	detected_frames = 0
	by_thresh = {'0.30': [], '0.35': [], '0.40': []}
	selected_frames = []
	with p.reference_log.open() as fh:
		for line in fh:
			if not line.strip():
				continue
			r = json.loads(line)
			fn = int(r['frame_number'])
			if r.get('detected_face_total'):
				detected_frames += 1
			d = r.get('closest_distance')
			if d is not None:
				if d <= cfg.distance_threshold:
					selected_frames.append(fn)
				if d <= 0.30:
					by_thresh['0.30'].append(fn)
				if d <= 0.35:
					by_thresh['0.35'].append(fn)
				if d <= 0.40:
					by_thresh['0.40'].append(fn)

	logged_total = _completed_frames(p.reference_log)
	sensitivity = {}
	for k, flist in by_thresh.items():
		br = build_bridged_ranges(flist, logged_total, max_gap=cfg.bridge_gap, expand=cfg.expand_frames)
		sensitivity[k] = {
			'raw_frames': len(flist),
			'bridged_frames': sum(e - s + 1 for s, e in br),
			'bridged_range_count': len(br),
		}

	summary = {
		'job_name': cfg.job_name or 'default',
		'source_path': str(cfg.source_path),
		'reference_path': str(cfg.reference_path),
		'target_path': str(cfg.target_path),
		'resolution': list(metadata['resolution']),
		'fps': fps,
		'duration_sec': round(logged_total / fps, 3),
		'frame_total': logged_total,
		'frames_with_any_face': detected_frames,
		'frames_with_reference': len(selected_frames),
		'frames_without_reference': logged_total - len(selected_frames),
		'distance_threshold': cfg.distance_threshold,
		'threshold_sensitivity': sensitivity,
		'scan_elapsed_sec': round(time.perf_counter() - started, 2),
	}
	p.reference_summary.write_text(json.dumps(summary, indent=2) + '\n')
	return summary
