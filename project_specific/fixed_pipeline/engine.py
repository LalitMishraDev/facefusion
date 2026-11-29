import os
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .config import HYPERSWAP_MODEL_PATH, INSWAPPER_MODEL_PATH, PipelineConfig, XSEG_MODEL_PATH
from .identity import compute_balanced_source_embedding, load_identity_pack


MODEL_SPECS = {
	'hyperswap_1a_256': {
		'path': HYPERSWAP_MODEL_PATH,
		'type': 'hyperswap',
		'size': (256, 256),
		'mean': 0.5,
		'std': 0.5,
	},
	'inswapper_128_fp16': {
		'path': INSWAPPER_MODEL_PATH,
		'type': 'inswapper',
		'size': (128, 128),
		'mean': 0.0,
		'std': 1.0,
	},
}


@dataclass
class StageTimers:
	frames_swapped: int = 0
	frames_passthrough: int = 0
	decode_sec: float = 0.0
	warp_sec: float = 0.0
	swap_sec: float = 0.0
	mask_sec: float = 0.0
	quality_sec: float = 0.0
	paste_sec: float = 0.0
	encode_sec: float = 0.0

	def summary(self, wall_sec: float) -> Dict:
		n = max(1, self.frames_swapped)
		total_frames = self.frames_swapped + self.frames_passthrough
		return {
			'wall_sec': round(wall_sec, 2),
			'frames_total': total_frames,
			'frames_swapped': self.frames_swapped,
			'frames_passthrough': self.frames_passthrough,
			'effective_overall_fps': round(total_frames / max(wall_sec, 1e-6), 2),
			'effective_swap_fps': round(self.frames_swapped / max(wall_sec, 1e-6), 2) if self.frames_swapped else 0.0,
			'per_swapped_frame_ms': {
				'warp': round(self.warp_sec / n * 1000, 2),
				'swap_onnx': round(self.swap_sec / n * 1000, 2),
				'mask': round(self.mask_sec / n * 1000, 2),
				'color_and_detail': round(self.quality_sec / n * 1000, 2),
				'paste_back': round(self.paste_sec / n * 1000, 2),
				'compute_total': round((self.warp_sec + self.swap_sec + self.mask_sec + self.quality_sec + self.paste_sec) / n * 1000, 2),
			},
			'stage_totals_sec': {
				'decode': round(self.decode_sec, 2),
				'warp': round(self.warp_sec, 2),
				'swap_onnx': round(self.swap_sec, 2),
				'mask': round(self.mask_sec, 2),
				'color_and_detail': round(self.quality_sec, 2),
				'paste_back': round(self.paste_sec, 2),
				'encode': round(self.encode_sec, 2),
			},
		}


def create_coreml_session(model_path: str, compute_units: str = 'ALL', intra_threads: int = 4) -> ort.InferenceSession:
	cache_dir = '.caches/coreml_fixed'
	os.makedirs(cache_dir, exist_ok=True)
	opts = ort.SessionOptions()
	opts.intra_op_num_threads = intra_threads
	providers = [
		(
			'CoreMLExecutionProvider',
			{
				'ModelFormat': 'MLProgram',
				'MLComputeUnits': compute_units,
				'SpecializationStrategy': 'FastPrediction',
				'ModelCacheDirectory': cache_dir,
			},
		),
		'CPUExecutionProvider',
	]
	return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


def build_box_mask(size: Tuple[int, int] = (256, 256), blur: float = 0.25) -> np.ndarray:
	w, h = size
	blur_amount = int(w * 0.5 * blur)
	blur_area = max(blur_amount // 2, 1)
	mask = np.ones((h, w), dtype=np.float32)
	mask[:blur_area, :] = 0.0
	mask[-blur_area:, :] = 0.0
	mask[:, :blur_area] = 0.0
	mask[:, -blur_area:] = 0.0
	if blur_amount > 0:
		mask = cv2.GaussianBlur(mask, (0, 0), blur_amount * 0.25)
	return mask.clip(0.0, 1.0)


def build_landmark68_mask(lm68: np.ndarray, affine_matrix: np.ndarray, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
	"""Opaque interior face mask from target's smoothed 68 landmarks with outer-edge-only feathering (FR-10)."""
	w, h = size
	pts = cv2.transform(lm68.reshape(1, -1, 2).astype(np.float32), affine_matrix.astype(np.float32)).reshape(-1, 2)
	brow_mid = 0.5 * (pts[19] + pts[24])
	nose_bridge = pts[27]
	up_vec = (brow_mid - nose_bridge) * 0.95
	forehead_pts = pts[17:27] + up_vec
	hull_pts = np.vstack([pts[0:17], forehead_pts]).astype(np.int32)
	hull = cv2.convexHull(hull_pts)

	mask = np.zeros((h, w), dtype=np.float32)
	cv2.fillConvexPoly(mask, hull, 1.0)

	# Dilate slightly before blurring so the full interior face stays 100% opaque (no target face bleed-through)
	dilate_px = max(3, int(round(w * 0.045)))
	kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
	mask = cv2.dilate(mask, kernel)
	sigma = max(2.5, w * 0.025)
	mask = cv2.GaussianBlur(mask, (0, 0), sigma)
	return mask.clip(0.0, 1.0)


def lab_skin_color_match(
	swapped_bgr: np.ndarray,
	target_bgr: np.ndarray,
	mask: np.ndarray,
	luma_strength: float = 0.65,
	chroma_strength: float = 0.30,
) -> np.ndarray:
	"""Split LAB matching: match scene lighting (L) cleanly while preserving source complexion (a, b) (FR-9)."""
	if luma_strength <= 0.0 and chroma_strength <= 0.0:
		return swapped_bgr
	m = mask > 0.35
	if int(m.sum()) < 64:
		return swapped_bgr

	src_lab = cv2.cvtColor(swapped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
	ref_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
	out_lab = src_lab.copy()
	strengths = (luma_strength, chroma_strength, chroma_strength)

	for c in range(3):
		s = strengths[c]
		if s <= 0.0:
			continue
		s_vals = src_lab[:, :, c][m]
		r_vals = ref_lab[:, :, c][m]
		s_mean, s_std = float(s_vals.mean()), float(s_vals.std()) + 1e-5
		r_mean, r_std = float(r_vals.mean()), float(r_vals.std()) + 1e-5
		ratio = float(np.clip(r_std / s_std, 0.78, 1.28))
		matched = np.clip((src_lab[:, :, c] - s_mean) * ratio + r_mean, 0.0, 255.0)
		out_lab[:, :, c] = src_lab[:, :, c] * (1.0 - s) + matched * s

	return cv2.cvtColor(np.clip(out_lab, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR)


def restore_high_freq_detail(swapped_bgr: np.ndarray, target_bgr: np.ndarray, strength: float = 0.0) -> np.ndarray:
	"""Optional subtle target high-frequency grain transfer (default 0.0 for hyperswap_1a_256)."""
	if strength <= 0.0:
		return swapped_bgr
	tgt_f = target_bgr.astype(np.float32)
	low = cv2.GaussianBlur(tgt_f, (0, 0), 1.6)
	detail = np.clip(tgt_f - low, -18.0, 18.0)
	out = np.clip(swapped_bgr.astype(np.float32) + strength * detail, 0.0, 255.0)
	return out.astype(np.uint8)


def paste_back_fast(frame: np.ndarray, crop_bgr: np.ndarray, crop_mask: np.ndarray, affine_matrix: np.ndarray) -> np.ndarray:
	h, w = frame.shape[:2]
	ch, cw = crop_bgr.shape[:2]
	inv_mat = cv2.invertAffineTransform(affine_matrix.astype(np.float32))
	corners = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32).reshape(-1, 1, 2)
	pts = cv2.transform(corners, inv_mat).reshape(-1, 2)
	x1 = int(max(0, np.floor(pts[:, 0].min())))
	y1 = int(max(0, np.floor(pts[:, 1].min())))
	x2 = int(min(w, np.ceil(pts[:, 0].max())))
	y2 = int(min(h, np.ceil(pts[:, 1].max())))
	pw, ph = x2 - x1, y2 - y1
	if pw <= 0 or ph <= 0:
		return frame

	paste_mat = inv_mat.copy()
	paste_mat[0, 2] -= x1
	paste_mat[1, 2] -= y1

	inv_mask = cv2.warpAffine(crop_mask, paste_mat, (pw, ph)).clip(0.0, 1.0)[..., None]
	inv_crop = cv2.warpAffine(crop_bgr, paste_mat, (pw, ph), borderMode=cv2.BORDER_REPLICATE)

	out = frame.copy()
	roi = out[y1:y2, x1:x2].astype(np.float32)
	blended = roi * (1.0 - inv_mask) + inv_crop.astype(np.float32) * inv_mask
	out[y1:y2, x1:x2] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
	return out


class FixedPairSwapEngine:
	"""Precomputed CoreML MLProgram+ALL swap engine (hyperswap_1a_256 or inswapper_128_fp16)."""

	def __init__(self, cfg: PipelineConfig, weight_override: Optional[float] = None):
		if cfg.swapper_model not in MODEL_SPECS:
			raise SystemExit(f'Unsupported swapper_model: {cfg.swapper_model}. Choose from {list(MODEL_SPECS)}')
		self.cfg = cfg
		self.spec = MODEL_SPECS[cfg.swapper_model]
		self.model_type = self.spec['type']
		self.crop_size: Tuple[int, int] = self.spec['size']
		self.matrix_scale = self.crop_size[0] / 128.0
		self.mean = float(self.spec['mean'])
		self.std = float(self.spec['std'])
		self.weight = cfg.swapper_weight if weight_override is None else weight_override

		source_data, ref_data, _ = load_identity_pack(cfg.paths)
		self.ref_emb = ref_data['embedding'].astype(np.float32)
		if self.model_type == 'hyperswap':
			self.base_source_emb = source_data['embedding_norm'].reshape(1, -1).astype(np.float32)
		else:
			self.base_source_emb = source_data['inswapper_embedding'].reshape(1, -1).astype(np.float32)

		self.source_embedding = compute_balanced_source_embedding(self.base_source_emb, self.ref_emb, self.weight)

		self.swapper_session = create_coreml_session(str(self.spec['path']), compute_units=cfg.compute_units, intra_threads=4)
		self.swapper_providers = self.swapper_session.get_providers()

		self.xseg_session: Optional[ort.InferenceSession] = None
		self.xseg_input_name: Optional[str] = None
		if cfg.use_occlusion and XSEG_MODEL_PATH.exists():
			self.xseg_session = create_coreml_session(str(XSEG_MODEL_PATH), compute_units=cfg.compute_units, intra_threads=4)
			self.xseg_input_name = self.xseg_session.get_inputs()[0].name

		self.box_mask = build_box_mask(self.crop_size, blur=cfg.mask_blur)

		# Warmup CoreML MLProgram graphs
		dummy_crop = np.zeros((1, 3, self.crop_size[1], self.crop_size[0]), dtype=np.float32)
		self.swapper_session.run(None, {'source': self.source_embedding, 'target': dummy_crop})
		if self.xseg_session is not None and self.xseg_input_name is not None:
			dummy_xseg = np.zeros((1, 256, 256, 3), dtype=np.float32)
			self.xseg_session.run(None, {self.xseg_input_name: dummy_xseg})

	def set_weight(self, weight: float) -> None:
		self.weight = weight
		self.source_embedding = compute_balanced_source_embedding(self.base_source_emb, self.ref_emb, weight)

	def _run_xseg(self, crop_bgr: np.ndarray) -> np.ndarray:
		assert self.xseg_session is not None and self.xseg_input_name is not None
		inp = crop_bgr if crop_bgr.shape[:2] == (256, 256) else cv2.resize(crop_bgr, (256, 256))
		inp = np.expand_dims(inp.astype(np.float32) / 255.0, axis=0)
		raw = self.xseg_session.run(None, {self.xseg_input_name: inp})[0][0]
		if raw.ndim == 3:
			raw = raw[:, :, 0]
		mask = raw.clip(0.0, 1.0).astype(np.float32)
		if mask.shape[:2] != (self.crop_size[1], self.crop_size[0]):
			mask = cv2.resize(mask, self.crop_size)
		mask = (cv2.GaussianBlur(mask, (0, 0), 5).clip(0.5, 1.0) - 0.5) * 2.0
		return mask.clip(0.0, 1.0)

	def swap_frame(
		self,
		frame: np.ndarray,
		geom: Dict,
		timers: Optional[StageTimers] = None,
	) -> np.ndarray:
		# Scale canonical 128x128 arcface_128 affine matrix to model crop size (2.0x for 256x256)
		affine_matrix = (geom['matrix'] * self.matrix_scale).astype(np.float32)
		lm68 = geom.get('lm68')
		score = float(geom.get('score', 1.0))
		yaw = float(geom.get('yaw', 0.0))

		# 1. Warp & prepare crop
		t0 = time.perf_counter()
		crop_bgr = cv2.warpAffine(frame, affine_matrix, self.crop_size, borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_LINEAR)
		inp = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
		if self.mean != 0.0 or self.std != 1.0:
			inp = (inp - self.mean) / self.std
		inp = inp.transpose(2, 0, 1)[None, ...]
		t1 = time.perf_counter()

		# 2. CoreML swapper forward pass
		out = self.swapper_session.run(None, {'source': self.source_embedding, 'target': inp})[0][0]
		out_hwc = out.transpose(1, 2, 0)
		if self.model_type == 'hyperswap':
			out_hwc = out_hwc * self.std + self.mean
		swapped_bgr = (np.clip(out_hwc, 0.0, 1.0)[:, :, ::-1] * 255.0).astype(np.uint8)
		t2 = time.perf_counter()

		# 3. Mask assembly (opaque interior 68-pt hull + feathered box + xseg_1 occlusion — v1 baseline)
		mask = self.box_mask
		if self.cfg.use_landmark_mask and lm68 is not None:
			lm_mask = build_landmark68_mask(lm68, affine_matrix, self.crop_size)
			mask = np.minimum(mask, lm_mask)
		if self.xseg_session is not None:
			occ_mask = self._run_xseg(crop_bgr)
			mask = np.minimum(mask, occ_mask)
		t3 = time.perf_counter()

		# 4. Split LAB lighting/color match (FR-9) + optional detail transfer + extreme-pose safeguard
		matched = lab_skin_color_match(
			swapped_bgr,
			crop_bgr,
			mask,
			luma_strength=self.cfg.luma_match_strength,
			chroma_strength=self.cfg.chroma_match_strength,
		)
		detailed = restore_high_freq_detail(matched, crop_bgr, strength=self.cfg.detail_strength)

		atten = 1.0
		if yaw > 0.65:
			atten *= float(np.clip(1.0 - (yaw - 0.65) * 0.65, 0.70, 1.0))
		if score < 0.40:
			atten *= float(np.clip(score / 0.40, 0.75, 1.0))
		final_mask = (mask * atten).clip(0.0, 1.0)
		t4 = time.perf_counter()

		# 5. Paste back
		result = paste_back_fast(frame, detailed, final_mask, affine_matrix)
		t5 = time.perf_counter()

		if timers is not None:
			timers.frames_swapped += 1
			timers.warp_sec += (t1 - t0)
			timers.swap_sec += (t2 - t1)
			timers.mask_sec += (t3 - t2)
			timers.quality_sec += (t4 - t3)
			timers.paste_sec += (t5 - t4)

		return result
