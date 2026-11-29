from dataclasses import dataclass, field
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
JOBS_DIR = DATA_DIR / 'jobs'

# Backward-compatible default Project 1 paths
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
class JobPaths:
	job_name: Optional[str]
	analysis_dir: Path
	cache_dir: Path
	output_dir: Path
	reference_log: Path
	reference_summary: Path
	identity_json: Path
	source_npz: Path
	reference_npz: Path
	shot_list: Path
	contact_sheet: Path
	geometry_pack: Path
	preview_sheet: Path
	preview_weights: Path
	preview_html: Path
	checkpoint: Path

	def ensure(self) -> None:
		self.analysis_dir.mkdir(parents=True, exist_ok=True)
		self.cache_dir.mkdir(parents=True, exist_ok=True)
		self.output_dir.mkdir(parents=True, exist_ok=True)


def resolve_job_paths(job_name: Optional[str] = None) -> JobPaths:
	"""Resolve isolated per-job paths, keeping Project 1 (job_name=None) completely untouched."""
	if not job_name or job_name == 'default':
		a_dir, c_dir, o_dir = ANALYSIS_DIR, CACHE_DIR, OUTPUT_DIR
	else:
		base = JOBS_DIR / job_name
		a_dir = base / 'analysis'
		c_dir = base / 'cache'
		o_dir = base / 'output'
	return JobPaths(
		job_name=job_name,
		analysis_dir=a_dir,
		cache_dir=c_dir,
		output_dir=o_dir,
		reference_log=a_dir / 'reference_frames.jsonl',
		reference_summary=a_dir / 'reference_frames_summary.json',
		identity_json=c_dir / 'identity.json',
		source_npz=c_dir / 'source_face.npz',
		reference_npz=c_dir / 'reference_face.npz',
		shot_list=c_dir / 'shot_list.json',
		contact_sheet=c_dir / 'presence_contact.jpg',
		geometry_pack=c_dir / 'geometry_pack.npz',
		preview_sheet=c_dir / 'preview_comparison.jpg',
		preview_weights=c_dir / 'preview_weights.jpg',
		preview_html=c_dir / 'preview_report.html',
		checkpoint=c_dir / 'encode_checkpoint.json',
	)


@dataclass
class PipelineConfig:
	source_path: Path
	reference_path: Path
	target_path: Path
	job_name: Optional[str] = None
	paths: JobPaths = field(default_factory=lambda: resolve_job_paths(None))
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
	video_bitrate: str = 'auto'  # 'auto' matches target resolution/bitrate, or explicit e.g. '1800k'
	one_euro_min_cutoff: float = 1.2
	one_euro_beta: float = 0.02
	one_euro_d_cutoff: float = 1.0


def single_file(directory: Path) -> Path:
	if not directory.exists():
		raise SystemExit(f'Directory does not exist: {directory}')
	files = sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith('.'))
	if len(files) != 1:
		raise SystemExit(f'{directory} must contain exactly one file, found: {[p.name for p in files]}')
	return files[0]


def default_config(
	job_name: Optional[str] = None,
	source_path: Optional[Path] = None,
	reference_path: Optional[Path] = None,
	target_path: Optional[Path] = None,
	**overrides,
) -> PipelineConfig:
	paths = resolve_job_paths(job_name)

	# Source defaults to shared data/source/ across all jobs
	resolved_source = Path(source_path) if source_path else single_file(SOURCE_DIR)

	# Reference & target default to data/jobs/<job>/{reference,target} when --job is set, else Project 1 dirs
	if job_name and job_name != 'default':
		job_base = JOBS_DIR / job_name
		resolved_ref = Path(reference_path) if reference_path else single_file(job_base / 'reference')
		resolved_target = Path(target_path) if target_path else single_file(job_base / 'target')
	else:
		resolved_ref = Path(reference_path) if reference_path else single_file(REFERENCE_DIR)
		resolved_target = Path(target_path) if target_path else single_file(TARGET_DIR)

	cfg = PipelineConfig(
		source_path=resolved_source,
		reference_path=resolved_ref,
		target_path=resolved_target,
		job_name=job_name,
		paths=paths,
	)
	for key, val in overrides.items():
		if val is not None and hasattr(cfg, key):
			setattr(cfg, key, val)
	return cfg


def resolve_auto_bitrate(target_path: Path, requested: str, width: int, height: int) -> str:
	"""Match or slightly exceed target video quality automatically for any resolution (360p..4K)."""
	if requested and requested.lower() != 'auto':
		return requested
	from facefusion.ffprobe import extract_static_video_metadata
	meta = extract_static_video_metadata(str(target_path))
	src_bps = int(meta.get('bit_rate') or 0)
	pixels = max(1, width * height)
	# Sensible VideoToolbox H.264 floor proportional to pixel area (360p -> ~1800k, 720p -> ~4500k, 1080p -> ~8500k)
	pixel_floor_kbps = int(round(max(1800.0, (pixels / (640 * 360)) * 1100.0)))
	src_kbps = int(round((src_bps / 1000.0) * 1.25)) if src_bps > 0 else 0
	target_kbps = min(20000, max(pixel_floor_kbps, src_kbps))
	return f'{target_kbps}k'


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
	h = hashlib.sha256()
	with path.open('rb') as f:
		while True:
			chunk = f.read(chunk_size)
			if not chunk:
				break
			h.update(chunk)
	return h.hexdigest()


def ensure_dirs(paths: Optional[JobPaths] = None) -> None:
	if paths is not None:
		paths.ensure()
	else:
		CACHE_DIR.mkdir(parents=True, exist_ok=True)
		OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def init_facefusion_state(source_path: Path, target_path: Path, log_level: str = 'error', paths: Optional[JobPaths] = None) -> None:
	import sys
	if str(ROOT) not in sys.path:
		sys.path.insert(0, str(ROOT))

	from facefusion import logger, state_manager
	from facefusion.args import apply_args
	from facefusion.program import create_program

	out_dir = paths.output_dir if paths else OUTPUT_DIR
	saved_argv = list(sys.argv)
	try:
		sys.argv = [
			'facefusion.py',
			'headless-run',
			'--config-path', str(ROOT / 'facefusion.ini'),
			'-s', str(source_path),
			'-t', str(target_path),
			'-o', str(out_dir / 'not_used.mp4'),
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
