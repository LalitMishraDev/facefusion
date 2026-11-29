import json
import sys
from pathlib import Path
from time import time

import numpy

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / 'data' / 'source'
TARGET_DIR = ROOT / 'data' / 'target'
REFERENCE_DIR = ROOT / 'data' / 'reference'
OUTPUT_DIR = ROOT / 'data' / 'analysis'
FRAME_LOG = OUTPUT_DIR / 'reference_frames.jsonl'
SUMMARY_PATH = OUTPUT_DIR / 'reference_frames_summary.json'

sys.path.insert(0, str(ROOT))


def single_file(directory : Path) -> Path:
	files = sorted(path for path in directory.iterdir() if path.is_file() and not path.name.startswith('.'))
	if len(files) != 1:
		raise SystemExit(str(directory) + ' must contain exactly one file, found: ' + ', '.join(path.name for path in files))
	return files[0]


def load_application_state(source_path : Path, target_path : Path) -> None:
	from facefusion import logger, state_manager
	from facefusion.args import apply_args
	from facefusion.program import create_program

	sys.argv = [
		'facefusion.py',
		'headless-run',
		'--config-path', str(ROOT / 'facefusion.ini'),
		'-s', str(source_path),
		'-t', str(target_path),
		'-o', str(OUTPUT_DIR / 'not_used.mp4'),
		'--execution-providers', 'coreml',
		'--execution-thread-count', '4',
		'--video-memory-strategy', 'tolerant'
	]
	program = create_program()
	apply_args(vars(program.parse_args()), state_manager.init_item)
	logger.init(state_manager.get_item('log_level'))


def prepare_models() -> None:
	from facefusion import face_classifier, face_detector, face_landmarker, face_recognizer

	checks = [
		face_detector.pre_check(),
		face_landmarker.pre_check(),
		face_recognizer.pre_check(),
		face_classifier.pre_check()
	]
	if not all(checks):
		raise SystemExit('model pre_check failed')


def normalised_distance(face, reference_face) -> float:
	from facefusion.face_selector import calculate_face_distance

	raw_distance = calculate_face_distance(face, reference_face)
	return float(numpy.interp(raw_distance, [ 0, 2 ], [ 0, 1 ]))


def reference_face_from_image(reference_path : Path, source_path : Path):
	from facefusion import state_manager
	from facefusion.face_creator import get_one_face, get_static_faces
	from facefusion.face_selector import sort_and_filter_faces
	from facefusion.vision import read_static_image, read_static_images

	source_faces = get_static_faces(read_static_images([ str(source_path) ]))
	reference_frame = read_static_image(str(reference_path))
	reference_faces = sort_and_filter_faces(source_faces, get_static_faces([ reference_frame ]))
	reference_face = get_one_face(reference_faces, state_manager.get_item('reference_face_position'))
	if reference_face is None:
		raise SystemExit('select_faces found no reference face in ' + str(reference_path))
	return reference_frame, reference_face


def completed_frames() -> int:
	if not FRAME_LOG.exists():
		return 0
	with FRAME_LOG.open() as handle:
		return sum(1 for line in handle if line.strip())


def contiguous_ranges(selected_frames : list) -> list:
	ranges = []
	start = None
	previous = None
	for frame_number in selected_frames:
		if start is None:
			start = frame_number
			previous = frame_number
			continue
		if frame_number == previous + 1:
			previous = frame_number
			continue
		ranges.append([ start, previous ])
		start = frame_number
		previous = frame_number
	if start is not None:
		ranges.append([ start, previous ])
	return ranges


def bridged_ranges(selected_frames : list, max_gap : int = 8, expand : int = 2, frame_total : int = 0) -> list:
	raw_ranges = contiguous_ranges(selected_frames)
	if not raw_ranges:
		return []
	merged = [ list(raw_ranges[0]) ]
	for start, end in raw_ranges[1:]:
		if start - merged[-1][1] - 1 <= max_gap:
			merged[-1][1] = end
		else:
			merged.append([ start, end ])
	if expand > 0:
		expanded = []
		max_index = max(0, frame_total - 1) if frame_total else merged[-1][1]
		for start, end in merged:
			s = max(0, start - expand)
			e = min(max_index, end + expand)
			if expanded and s <= expanded[-1][1] + 1:
				expanded[-1][1] = max(expanded[-1][1], e)
			else:
				expanded.append([ s, e ])
		return expanded
	return merged


def count_frames_in_ranges(ranges : list) -> int:
	return sum(end - start + 1 for start, end in ranges)


def analyse() -> None:
	from facefusion import state_manager, video_manager
	from facefusion.face_creator import get_many_faces
	from facefusion.face_selector import find_match_faces
	from facefusion.ffprobe import extract_static_video_metadata, probe_video_entries

	source_path = single_file(SOURCE_DIR)
	target_path = single_file(TARGET_DIR)
	reference_path = single_file(REFERENCE_DIR)
	OUTPUT_DIR.mkdir(parents = True, exist_ok = True)

	load_application_state(source_path, target_path)
	prepare_models()
	reference_frame, reference_face = reference_face_from_image(reference_path, source_path)

	metadata = extract_static_video_metadata(str(target_path))
	video_entries = probe_video_entries(str(target_path), [ 'nb_frames' ])
	nb_frames_str = video_entries.get('nb_frames', '')
	frame_total = int(nb_frames_str) if nb_frames_str.isdigit() else metadata.get('frame_total')
	fps = metadata.get('fps')
	distance_threshold = state_manager.get_item('reference_face_distance')
	start_frame = completed_frames()
	if start_frame > frame_total:
		raise SystemExit('log has more rows than the target frame count')

	started = time()
	if start_frame < frame_total:
		reader = video_manager.get_reader(str(target_path), 'project_reference_analysis')
		if start_frame:
			video_manager.drain_video_reader(reader, start_frame)

		log_handle = FRAME_LOG.open('a')
		try:
			for frame_number in range(start_frame, frame_total):
				vision_frame = video_manager.read_video_frame(reader)
				if vision_frame is None:
					if frame_number >= frame_total - 2:
						frame_total = frame_number
						break
					raise SystemExit('reader stopped unexpectedly at frame ' + str(frame_number))

				target_faces = get_many_faces([ vision_frame ])
				selected_faces = find_match_faces([ reference_face ], target_faces, distance_threshold)
				distances = [ normalised_distance(face, reference_face) for face in target_faces ]
				record = {
					'frame_number': frame_number,
					'time_sec': frame_number / fps,
					'detected_face_total': len(target_faces),
					'selected_face_total': len(selected_faces),
					'closest_distance': min(distances) if distances else None
				}
				log_handle.write(json.dumps(record) + '\n')
				if frame_number % 100 == 0:
					log_handle.flush()
					print(json.dumps({ 'frame_number': frame_number, 'frame_total': frame_total, 'elapsed_sec': round(time() - started, 3) }), flush = True)
		finally:
			log_handle.flush()
			log_handle.close()
			video_manager.close_video_reader(reader)

	selected_frames = []
	detected_frames = 0
	frames_by_threshold = { '0.30': [], '0.35': [], '0.40': [] }
	with FRAME_LOG.open() as handle:
		for line in handle:
			if not line.strip():
				continue
			record = json.loads(line)
			frame_no = record.get('frame_number')
			if record.get('detected_face_total'):
				detected_frames += 1
			if record.get('selected_face_total'):
				selected_frames.append(frame_no)
			dist = record.get('closest_distance')
			if dist is not None:
				if dist <= 0.30:
					frames_by_threshold['0.30'].append(frame_no)
				if dist <= 0.35:
					frames_by_threshold['0.35'].append(frame_no)
				if dist <= 0.40:
					frames_by_threshold['0.40'].append(frame_no)

	logged_total = completed_frames()
	bridged_by_threshold = {}
	for key, flist in frames_by_threshold.items():
		br = bridged_ranges(flist, max_gap = 8, expand = 2, frame_total = logged_total)
		bridged_by_threshold[key] = {
			'raw_frames': len(flist),
			'bridged_frames': count_frames_in_ranges(br),
			'bridged_range_count': len(br)
		}

	summary = {
		'source_path': str(source_path),
		'reference_path': str(reference_path),
		'target_path': str(target_path),
		'face_selector_mode': state_manager.get_item('face_selector_mode'),
		'face_detector_model': state_manager.get_item('face_detector_model'),
		'face_detector_size': state_manager.get_item('face_detector_size'),
		'face_detector_score': state_manager.get_item('face_detector_score'),
		'face_landmarker_score': state_manager.get_item('face_landmarker_score'),
		'face_detector_angles': state_manager.get_item('face_detector_angles'),
		'reference_face_position': state_manager.get_item('reference_face_position'),
		'reference_face_distance': distance_threshold,
		'execution_providers': state_manager.get_item('execution_providers'),
		'fps': fps,
		'duration_sec': metadata.get('duration'),
		'resolution': list(metadata.get('resolution')),
		'frame_total': logged_total,
		'logged_frame_total': logged_total,
		'frames_with_any_face': detected_frames,
		'frames_with_reference': len(selected_frames),
		'frames_without_reference': logged_total - len(selected_frames),
		'reference_ranges': contiguous_ranges(selected_frames),
		'bridged_reference_ranges': bridged_ranges(selected_frames, max_gap = 8, expand = 2, frame_total = logged_total),
		'threshold_sensitivity': bridged_by_threshold,
		'analysis_elapsed_sec': round(time() - started, 3)
	}
	SUMMARY_PATH.write_text(json.dumps(summary, indent = 2) + '\n')
	print(json.dumps(summary), flush = True)


if __name__ == '__main__':
	analyse()
