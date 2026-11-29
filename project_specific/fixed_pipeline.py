#!/usr/bin/env python3
"""Fixed-Source / Multi-Target Apple M1 CoreML Face-Swap Pipeline CLI.

Keeps Project 1 (--job default, omitted) completely untouched while letting you run
any new target video + reference image using the same shared source face (data/source/)
in its own isolated folder under data/jobs/<job_name>/.

Subcommands:
  scan               Step A2: Resumable presence scan across target video -> analysis/reference_frames.jsonl
  prepare-shotlist   Step A1 + A3: Identity pack + shot_list.json + presence_contact.jpg
  preview            Step B: Side-by-side preview sheet + weight calibration + HTML report
  slice              Step 4: Short video slice (default 30s) with stage timings & projected full ETA
  prepare-geometry   Step A4: Range-local One-Euro smoothed geometry_pack.npz for included frames
  run                Step C: Full single-pass VideoToolbox encode with chunk checkpointing + AAC copy
  run-all            End-to-end: scan -> prepare-shotlist -> preview -> prepare-geometry -> run
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')

from fixed_pipeline.config import default_config
from fixed_pipeline.geometry import build_geometry_for_ranges
from fixed_pipeline.identity import build_identity_pack
from fixed_pipeline.preview import generate_preview_gate
from fixed_pipeline.runner import run_full_encode, run_slice_validation
from fixed_pipeline.scanner import run_presence_scan
from fixed_pipeline.shot_list import build_shot_list, generate_contact_sheet, load_shot_list


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description='Fixed-Source / Multi-Target Apple M1 CoreML Face-Swap Pipeline')
	sub = parser.add_subparsers(dest='cmd', required=True)

	def add_common(p: argparse.ArgumentParser):
		p.add_argument('--job', type=str, default=None, help='Isolated job name (stores files under data/jobs/<job>/; omit for Project 1 default)')
		p.add_argument('--source', type=Path, default=None, help='Override source face image (defaults to shared data/source/)')
		p.add_argument('--reference', type=Path, default=None, help='Reference face image (defaults to data/jobs/<job>/reference/ or data/reference/)')
		p.add_argument('--target', type=Path, default=None, help='Target video path (defaults to data/jobs/<job>/target/ or data/target/)')
		p.add_argument('--model', choices=['hyperswap_1a_256', 'inswapper_128_fp16'], default='hyperswap_1a_256', help='Swapper model (default: hyperswap_1a_256)')
		p.add_argument('--threshold', type=float, default=0.30, help='Reference face distance threshold (default: 0.30)')
		p.add_argument('--bridge-gap', type=int, default=8, help='Bridge absent gaps <= N frames (default: 8)')
		p.add_argument('--expand', type=int, default=2, help='Expand each range by N frames on each side (default: 2)')
		p.add_argument('--weight', type=float, default=0.65, help='face_swapper_weight (default: 0.65)')
		p.add_argument('--luma-strength', type=float, default=0.65, help='LAB lighting/luminance match 0..1 (default: 0.65)')
		p.add_argument('--chroma-strength', type=float, default=0.30, help='LAB skin chroma match 0..1 (default: 0.30)')
		p.add_argument('--detail-strength', type=float, default=0.0, help='Target high-freq grain transfer 0..1 (default: 0.0)')
		p.add_argument('--no-occlusion', action='store_true', help='Disable xseg_1 occlusion mask')
		p.add_argument('--no-landmark-mask', action='store_true', help='Disable 68-landmark face hull mask')
		p.add_argument('--compute-units', choices=['ALL', 'CPUAndGPU'], default='ALL', help='CoreML MLComputeUnits (default: ALL = GPU+ANE)')
		p.add_argument('--workers', type=int, default=1, help='Parallel CoreML swapper sessions (1 or 2)')
		p.add_argument('--bitrate', type=str, default='auto', help='VideoToolbox H.264 bitrate (default: auto matches resolution/source bitrate)')

	p_scan = sub.add_parser('scan', help='Run resumable A2 presence scan across target video')
	add_common(p_scan)
	p_scan.add_argument('--force', action='store_true', help='Restart scan from frame 0 even if log exists')

	p_shot = sub.add_parser('prepare-shotlist', help='Build A1 identity pack + A3 shot list & contact sheet')
	add_common(p_shot)
	p_shot.add_argument('--force', action='store_true', help='Rebuild identity pack even if cached')

	p_geom = sub.add_parser('prepare-geometry', help='Build A4 smoothed geometry pack for all included ranges')
	add_common(p_geom)

	p_prev = sub.add_parser('preview', help='Generate Step B preview comparison sheet & HTML report')
	add_common(p_prev)

	p_slice = sub.add_parser('slice', help='Encode a real N-second included video slice with timings')
	add_common(p_slice)
	p_slice.add_argument('--seconds', type=float, default=30.0, help='Slice duration in seconds (default: 30)')
	p_slice.add_argument('-o', '--output', type=Path, default=None, help='Output slice MP4 path')

	p_run = sub.add_parser('run', help='Run Step C full single-pass VideoToolbox encode')
	add_common(p_run)
	p_run.add_argument('-o', '--output', type=Path, default=None, help='Final output MP4 path')
	p_run.add_argument('--chunk-frames', type=int, default=7500, help='Checkpoint chunk size in frames (default: 7500)')
	p_run.add_argument('--no-resume', action='store_true', help='Ignore previous chunk checkpoints')

	p_all = sub.add_parser('run-all', help='Run full pipeline: scan -> prepare-shotlist -> preview -> prepare-geometry -> run')
	add_common(p_all)
	p_all.add_argument('-o', '--output', type=Path, default=None, help='Final output MP4 path')
	p_all.add_argument('--chunk-frames', type=int, default=7500, help='Checkpoint chunk size in frames (default: 7500)')
	p_all.add_argument('--force-scan', action='store_true', help='Restart presence scan from frame 0')
	p_all.add_argument('--no-resume', action='store_true', help='Ignore previous chunk checkpoints')

	return parser


def main():
	args = build_parser().parse_args()
	cfg = default_config(
		job_name=args.job,
		source_path=args.source,
		reference_path=args.reference,
		target_path=args.target,
		swapper_model=args.model,
		distance_threshold=args.threshold,
		bridge_gap=args.bridge_gap,
		expand_frames=args.expand,
		swapper_weight=args.weight,
		luma_match_strength=args.luma_strength,
		chroma_match_strength=args.chroma_strength,
		detail_strength=args.detail_strength,
		use_occlusion=not args.no_occlusion,
		use_landmark_mask=not args.no_landmark_mask,
		compute_units=args.compute_units,
		workers=args.workers,
		video_bitrate=args.bitrate,
	)

	if args.cmd == 'scan':
		summary = run_presence_scan(cfg, force=args.force)
		print(json.dumps(summary, indent=2))

	elif args.cmd == 'prepare-shotlist':
		id_meta = build_identity_pack(cfg, force=args.force)
		shot_list = build_shot_list(cfg)
		sheet = generate_contact_sheet(cfg, shot_list)
		print(json.dumps({
			'job_name': cfg.job_name or 'default',
			'identity': id_meta,
			'shot_list_summary': {
				'resolution': shot_list['resolution'],
				'frame_count': shot_list['frame_count'],
				'included_frames': shot_list['included_frames'],
				'excluded_frames': shot_list['excluded_frames'],
				'included_ratio': shot_list['included_ratio'],
				'range_count': shot_list['range_count'],
			},
			'contact_sheet': str(sheet),
		}, indent=2))

	elif args.cmd == 'prepare-geometry':
		build_identity_pack(cfg, force=False)
		shot_list = load_shot_list(cfg.paths)
		build_geometry_for_ranges(
			cfg,
			shot_list['ranges'],
			fps=float(shot_list['fps']),
			frame_total=int(shot_list['frame_count']),
			save_path=cfg.paths.geometry_pack,
		)

	elif args.cmd == 'preview':
		build_identity_pack(cfg, force=False)
		stats = generate_preview_gate(cfg)
		print(json.dumps(stats, indent=2))

	elif args.cmd == 'slice':
		build_identity_pack(cfg, force=False)
		stats = run_slice_validation(cfg, seconds=args.seconds, output_path=args.output)
		print(json.dumps(stats, indent=2))

	elif args.cmd == 'run':
		build_identity_pack(cfg, force=False)
		stats = run_full_encode(
			cfg,
			output_path=args.output,
			chunk_frames=args.chunk_frames,
			resume=not args.no_resume,
		)
		print(json.dumps(stats, indent=2))

	elif args.cmd == 'run-all':
		scan_summary = run_presence_scan(cfg, force=args.force_scan)
		shot_list = build_shot_list(cfg)
		generate_contact_sheet(cfg, shot_list)
		generate_preview_gate(cfg)
		build_geometry_for_ranges(
			cfg,
			shot_list['ranges'],
			fps=float(shot_list['fps']),
			frame_total=int(shot_list['frame_count']),
			save_path=cfg.paths.geometry_pack,
		)
		run_stats = run_full_encode(
			cfg,
			output_path=args.output,
			chunk_frames=args.chunk_frames,
			resume=not args.no_resume,
		)
		print(json.dumps({
			'scan': scan_summary,
			'run': run_stats,
		}, indent=2))


if __name__ == '__main__':
	main()
