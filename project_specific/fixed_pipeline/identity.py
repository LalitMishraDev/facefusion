import json
import time
from typing import Dict, Optional, Tuple

import numpy as np

from .config import (
	INSWAPPER_MODEL_PATH,
	JobPaths,
	PipelineConfig,
	ensure_dirs,
	file_sha256,
	init_facefusion_state,
	resolve_job_paths,
)


def is_identity_pack_valid(cfg: PipelineConfig) -> bool:
	p = cfg.paths
	if not (p.identity_json.exists() and p.source_npz.exists() and p.reference_npz.exists()):
		return False
	try:
		meta = json.loads(p.identity_json.read_text())
		return (
			meta.get('source_sha256') == file_sha256(cfg.source_path)
			and meta.get('reference_sha256') == file_sha256(cfg.reference_path)
			and meta.get('swapper_model') == INSWAPPER_MODEL_PATH.name
		)
	except Exception:
		return False


def build_identity_pack(cfg: PipelineConfig, force: bool = False) -> Dict:
	"""Step A1: Extract and cache source face + swapper tensor and reference embedding once per job."""
	p = cfg.paths
	ensure_dirs(p)
	if not force and is_identity_pack_valid(cfg):
		return json.loads(p.identity_json.read_text())

	t0 = time.perf_counter()
	init_facefusion_state(cfg.source_path, cfg.target_path, paths=p)

	from facefusion import face_detector, face_landmarker, face_recognizer
	from facefusion.face_creator import get_one_face, get_static_faces
	from facefusion.face_helper import warp_face_by_face_landmark_5
	from facefusion.face_selector import sort_faces_by_order
	from facefusion.model_helper import get_static_model_initializer
	from facefusion.vision import read_static_image

	for mod in (face_detector, face_landmarker, face_recognizer):
		if not mod.pre_check():
			raise SystemExit(f'Model pre_check failed for {mod.__name__}')

	source_img = read_static_image(str(cfg.source_path))
	ref_img = read_static_image(str(cfg.reference_path))

	source_faces = sort_faces_by_order(get_static_faces([source_img]), 'large-small')
	source_face = get_one_face(source_faces, 0)
	if source_face is None:
		raise SystemExit(f'No face detected in source image: {cfg.source_path}')

	ref_faces = sort_faces_by_order(get_static_faces([ref_img]), 'large-small')
	ref_face = get_one_face(ref_faces, 0)
	if ref_face is None:
		raise SystemExit(f'No face detected in reference image: {cfg.reference_path}')

	model_initializer = get_static_model_initializer(str(INSWAPPER_MODEL_PATH))
	src_emb = source_face.embedding.reshape((1, -1)).astype(np.float32)
	inswapper_source_embedding = (np.dot(src_emb, model_initializer) / np.linalg.norm(src_emb)).astype(np.float32)

	source_crop, _ = warp_face_by_face_landmark_5(source_img, source_face.landmark_set['5/68'], 'arcface_128', (128, 128))
	sb = source_face.bounding_box.astype(np.float32)
	rb = ref_face.bounding_box.astype(np.float32)

	np.savez_compressed(
		p.source_npz,
		crop=source_crop,
		bounding_box=sb,
		landmark_5=source_face.landmark_set['5/68'].astype(np.float32),
		landmark_68=source_face.landmark_set['68'].astype(np.float32),
		embedding=source_face.embedding.astype(np.float32),
		embedding_norm=source_face.embedding_norm.astype(np.float32),
		inswapper_embedding=inswapper_source_embedding,
	)

	np.savez_compressed(
		p.reference_npz,
		bounding_box=rb,
		landmark_5=ref_face.landmark_set['5/68'].astype(np.float32),
		embedding=ref_face.embedding.astype(np.float32),
		embedding_norm=ref_face.embedding_norm.astype(np.float32),
	)

	elapsed = round(time.perf_counter() - t0, 3)
	meta = {
		'job_name': cfg.job_name or 'default',
		'source_path': str(cfg.source_path),
		'source_sha256': file_sha256(cfg.source_path),
		'source_image_size': [int(source_img.shape[1]), int(source_img.shape[0])],
		'source_face_box_size': [int(sb[2] - sb[0]), int(sb[3] - sb[1])],
		'source_faces_detected': len(source_faces),
		'reference_path': str(cfg.reference_path),
		'reference_sha256': file_sha256(cfg.reference_path),
		'reference_image_size': [int(ref_img.shape[1]), int(ref_img.shape[0])],
		'reference_face_box_size': [int(rb[2] - rb[0]), int(rb[3] - rb[1])],
		'reference_faces_detected': len(ref_faces),
		'swapper_model': INSWAPPER_MODEL_PATH.name,
		'elapsed_sec': elapsed,
	}
	p.identity_json.write_text(json.dumps(meta, indent=2) + '\n')
	return meta


def load_identity_pack(paths: Optional[JobPaths] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict]:
	p = paths or resolve_job_paths(None)
	source_data = dict(np.load(p.source_npz))
	ref_data = dict(np.load(p.reference_npz))
	meta = json.loads(p.identity_json.read_text())
	return source_data, ref_data, meta


def compute_balanced_source_embedding(
	inswapper_source_embedding: np.ndarray,
	reference_embedding: np.ndarray,
	weight: float,
) -> np.ndarray:
	"""Match FaceFusion's balance_source_embedding() once using the fixed target identity."""
	interp_w = float(np.interp(weight, [0.0, 1.0], [0.35, -0.35]))
	tgt_norm = reference_embedding / np.linalg.norm(reference_embedding)
	src = inswapper_source_embedding.reshape(1, -1).astype(np.float32)
	tgt = tgt_norm.reshape(1, -1).astype(np.float32)
	balanced = src * (1.0 - interp_w) + tgt * interp_w
	return balanced.astype(np.float32)
