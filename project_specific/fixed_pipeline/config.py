from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
SOURCE_DIR = DATA_DIR / 'source'
REFERENCE_DIR = DATA_DIR / 'reference'
TARGET_DIR = DATA_DIR / 'target'
ANALYSIS_DIR = DATA_DIR / 'analysis'
CACHE_DIR = DATA_DIR / 'cache'
OUTPUT_DIR = DATA_DIR / 'output'

REFERENCE_LOG_PATH = ANALYSIS_DIR / 'reference_frames.jsonl'
IDENTITY_JSON_PATH = CACHE_DIR / 'identity.json'
SOURCE_NPZ_PATH = CACHE_DIR / 'source_face.npz'
REFERENCE_NPZ_PATH = CACHE_DIR / 'reference_face.npz'
SHOT_LIST_PATH = CACHE_DIR / 'shot_list.json'
CONTACT_SHEET_PATH = CACHE_DIR / 'presence_contact.jpg'
GEOMETRY_PACK_PATH = CACHE_DIR / 'geometry_pack.npz'
PREVIEW_SHEET_PATH = CACHE_DIR / 'preview_comparison.jpg'
PREVIEW_WEIGHTS_PATH = CACHE_DIR / 'preview_weights.jpg'
PREVIEW_HTML_PATH = CACHE_DIR / 'preview_report.html'
CHECKPOINT_PATH = CACHE_DIR / 'encode_checkpoint.json'

INSWAPPER_MODEL_PATH = ROOT / '.assets' / 'models' / 'inswapper_128_fp16.onnx'
HYPERSWAP_MODEL_PATH = ROOT / '.assets' / 'models' / 'hyperswap_1a_256.onnx'
XSEG_MODEL_PATH = ROOT / '.assets' / 'models' / 'xseg_1.onnx'


@dataclass
class PipelineConfig:
	source_path: Path
	reference_path: Path
	target_path: Path
	swapper_model: str = 'hyperswap_1a_256'  # 'hyperswap_1a_256' or 'inswapper_128_fp16'
	distance_threshold: float = 0.30
	bridge_gap: int = 8
	expand_frames: int = 2
	cut_jump_ratio: float = 0.25
	swapper_weight: float = 0.65
	luma_match_strength: float = 0.65
	chroma_match_strength: float = 0.30
	detail_strength: float = 0.0
	use_occlusion: bool = True
	use_landmark_mask: bool = True
	mask_blur: float = 0.25
	compute_units: str = 'ALL'  # 'ALL' (GPU+ANE) or 'CPUAndGPU'
	workers: int = 1
	video_bitrate: str = '1800k'
	one_euro_min_cutoff: float = 1.2
	one_euro_beta: float = 0.02
	one_euro_d_cutoff: float = 1.0


def single_file(directory: Path) -> Path:
	files = sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith('.'))
	if len(files) != 1:
		raise SystemExit(f'{directory} must contain exactly one file, found: {[p.name for p in files]}')
	return files[0]


def default_config(**overrides) -> PipelineConfig:
	cfg = PipelineConfig(
		source_path=single_file(SOURCE_DIR),
		reference_path=single_file(REFERENCE_DIR),
		target_path=single_file(TARGET_DIR),
	)
	for key, val in overrides.items():
		if val is not None and hasattr(cfg, key):
			setattr(cfg, key, val)
	return cfg


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
	h = hashlib.sha256()
	with path.open('rb') as f:
		while True:
			chunk = f.read(chunk_size)
			if not chunk:
				break
			h.update(chunk)
	return h.hexdigest()


def ensure_dirs() -> None:
	CACHE_DIR.mkdir(parents=True, exist_ok=True)
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def init_facefusion_state(source_path: Path, target_path: Path, log_level: str = 'error') -> None:
	import sys
	if str(ROOT) not in sys.path:
		sys.path.insert(0, str(ROOT))

	from facefusion import logger, state_manager
	from facefusion.args import apply_args
	from facefusion.program import create_program

	saved_argv = list(sys.argv)
	try:
		sys.argv = [
			'facefusion.py',
			'headless-run',
			'--config-path', str(ROOT / 'facefusion.ini'),
			'-s', str(source_path),
			'-t', str(target_path),
			'-o', str(OUTPUT_DIR / 'not_used.mp4'),
			'--workflow-mode', 'image-to-video',
			'--execution-providers', 'coreml',
			'--execution-thread-count', '4',
			'--video-memory-strategy', 'tolerant',
			'--processors', 'face_swapper',
			'--face-swapper-model', 'inswapper_128_fp16',
			'--face-swapper-pixel-boost', '128x128',
			'--log-level', log_level,
		]
		program = create_program()
		apply_args(vars(program.parse_args()), state_manager.init_item)
		logger.init(log_level)
	finally:
		sys.argv = saved_argv
