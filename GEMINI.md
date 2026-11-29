# FaceFusion Custom Project — Session Context

This file is automatically loaded at the start of every session in this repository.

## Required Project Context & Memory
Read and follow the preferences and project specifications stored in:
- `memory/PREFERENCES.md` — user preferences (visual SVG + styled Mermaid diagrams, git workflow on `test`, fixed-source/fixed-target optimisation goals, security rules)
- `doc/PROJECT_CONTEXT.md` — FaceFusion 3.9.2 codebase architecture and module map
- `doc/optimisation/OPTIMISATION_REQUIREMENTS.md` — speed & visual quality requirements (`FR-1` to `FR-10`)
- `doc/optimisation/FACE_SWAP_CURRENT_FLOW.md` & `doc/optimisation/face_swap_current_flow.svg` — current pipeline flow and bottleneck map

## Core Working Rules for Every Session
1. **Branch discipline:** Keep `master` aligned with `upstream`; apply custom project changes on `test` (pushed to `origin`). Never commit `venv/`.
2. **Visual documentation standard:** Whenever creating or updating flowcharts/architecture docs, produce an embedded `.svg` visual diagram plus color-coded styled Mermaid diagrams.
3. **Custom project assumptions:** Source face and target video are **fixed** for this project. Prioritise precomputation, caching, hardware acceleration, and fixing the four documented visual defects (60% wobble, 10% cartoonish texture, skin mismatch, eye/nose/lip/face-size distortion).
4. **Credentials:** Never ask the user to paste PATs or secrets into chat.
