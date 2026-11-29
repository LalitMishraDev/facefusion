#!/usr/bin/env python3
"""Fixed-Pair FaceFusion Custom Pipeline CLI (Apple M1 CoreML MLProgram+ALL + VideoToolbox).

Subcommands:
  prepare-shotlist   Step A1 (identity pack) + Step A3 (shot_list.json + presence_contact.jpg)
  prepare-geometry   Step A4 (range-local One-Euro smoothed geometry_pack.npz for included frames)
  preview            Step B  (side-by-side sample frames + weight calibration sheet + HTML viewer)
  slice              Step 4  (30s real video slice with full smoothing, quality fixes, audio & stage timings)
  run                Step C  (full 28,388-frame single-pass VideoToolbox encode with chunk checkpointing)
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')

from fixed_pipeline.config import GEOMETRY_PACK_PATH, default_config
from fixed_pipeline.geometry import build_geometry_for_ranges
from fixed_pipeline.identity import build_identity_pack
from fixed_pipeline.preview import generate_preview_gate
from fixed_pipeline.runner import run_full_encode, run_slice_validation
from fixed_pipeline.shot_list import build_shot_list, generate_contact_sheet, load_shot_list


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description='Fixed-Pair Apple M1 CoreML Face-Swap Pipeline')
	sub = parser.add_subparsers(dest='cmd', required=True)

	def add_common(p: argparse.ArgumentParser):
		p.add_argument('--model', choices=['hyperswap_1a_256', 'inswapper_128_fp16'], default='hyperswap_1a_256', help='Swapper model (default: hyperswap_1a_256)')
		p.add_argument('--threshold', type=float, default=0.30, help='Reference face distance threshold (default: 0.30)')
		p.add_argument('--bridge-gap', type=int, default=8, help='Bridge absent gaps <= N frames (default: 8)')
		p.add_argument('--expand', type=int, default=2, help='Expand each range by N frames on each side (default: 2)')
		p.add_argument('--weight', type=float, default=0.65, help='face_swapper_weight (default: 0.65; higher = stronger source identity)')
		p.add_argument('--luma-strength', type=float, default=0.65, help='LAB lighting/luminance match 0..1 (default: 0.65)')
		p.add_argument('--chroma-strength', type=float, default=0.30, help='LAB skin chroma match 0..1 (default: 0.30)')
		p.add_argument('--detail-strength', type=float, default=0.0, help='Target high-freq grain transfer 0..1 (default: 0.0)')
		p.add_argument('--no-occlusion', action='store_true', help='Disable xseg_1 occlusion mask for max speed (~13-16 fps)')
		p.add_argument('--no-landmark-mask', action='store_true', help='Disable 68-landmark face hull mask')
		p.add_argument('--compute-units', choices=['ALL', 'CPUAndGPU'], default='ALL', help='CoreML MLComputeUnits (default: ALL = GPU+ANE)')
		p.add_argument('--workers', type=int, default=1, help='Parallel CoreML swapper sessions (1 or 2)')
		p.add_argument('--bitrate', type=str, default='1800k', help='VideoToolbox H.264 target bitrate (default: 1800k)')

	p_shot = sub.add_parser('prepare-shotlist', help='Build A1 identity pack + A3 shot list & contact sheet')
	add_common(p_shot)
	p_shot.add_argument('--force', action='store_true', help='Rebuild identity pack even if cached')

	p_geom = sub.add_parser('prepare-geometry', help='Build A4 smoothed geometry pack for all included ranges')
	add_common(p_geom)

	p_prev = sub.add_parser('preview', help='Generate Step B preview comparison sheet & HTML report')
	add_common(p_prev)

	p_slice = sub.add_parser('slice', help='Encode a real 30s included video slice with timings')
	add_common(p_slice)
	p_slice.add_argument('--seconds', type=float, default=30.0, help='Slice duration in seconds (default: 30)')
	p_slice.add_argument('-o', '--output', type=Path, default=None, help='Output slice MP4 path')

	p_run = sub.add_parser('run', help='Run Step C full 28,388-frame VideoToolbox encode')
	add_common(p_run)
	p_run.add_argument('-o', '--output', type=Path, default=None, help='Final output MP4 path')
	p_run.add_argument('--chunk-frames', type=int, default=7500, help='Checkpoint chunk size in frames (default: 7500)')
	p_run.add_argument('--no-resume', action='store_true', help='Ignore previous chunk checkpoints')

	return parser


def main():
	args = build_parser().parse_args()
	cfg = default_config(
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

	if args.cmd == 'prepare-shotlist':
		id_meta = build_identity_pack(cfg, force=args.force)
		shot_list = build_shot_list(cfg)
		sheet = generate_contact_sheet(cfg, shot_list)
		print(json.dumps({
			'identity': id_meta,
			'shot_list_summary': {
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
		shot_list = load_shot_list()
		build_geometry_for_ranges(
			cfg,
			shot_list['ranges'],
			fps=float(shot_list['fps']),
			frame_total=int(shot_list['frame_count']),
			save_path=GEOMETRY_PACK_PATH,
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


if __name__ == '__main__':
	main()
