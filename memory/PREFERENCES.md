# Project Memory & User Preferences

**Owner:** Lalit Mishra (`LalitMishraDev`)  
**Repository:** `https://github.com/LalitMishraDev/facefusion.git` (`origin`) · `https://github.com/facefusion/facefusion` (`upstream`)

---

## 1. Documentation & Visual Representation Preferences
- **Always prefer visual diagrams** when explaining flows or architectures:
  - Generate standalone crisp **`.svg` vector diagrams** and embed them in Markdown docs (`![alt](./diagram.svg)`).
  - Use **styled Mermaid diagrams** (`subgraph` grouping + `classDef` color coding for bottlenecks and defect points) alongside SVG visuals in documentation.
- Keep documentation organized under `doc/`:
  - General architecture: `doc/PROJECT_CONTEXT.md`
  - Optimisation specs & diagrams: `doc/optimisation/`
- Maintain persistent project preferences and session context in `memory/`.

---

## 2. Git & Repository Workflow Preferences
- **`master`** branch mirrors clean upstream FaceFusion (`upstream/master`). Do not commit custom project hacks directly to `master`.
- **`test`** branch is the custom active development branch (`origin/test`).
- **Never commit `venv/`** (or large local environment/model folders).
- Check before committing untracked documentation or scratch directories (`doc/`, `memory/`, `data/`).
- **Security:** Never ask the user to paste tokens, passwords, or GitHub PATs in chat; provide terminal commands so credentials stay in local `osxkeychain`.

---

## 3. Custom Project Context & Goals
- **Fixed-Input Constraint:** In this custom project, **both the source face and target video are fixed** — optimise aggressively around precomputation, caching, and custom fast paths rather than general-purpose dynamic inputs.
- **Performance Target:** Baseline 15-minute, 360p, < 100 MB video takes **30+ hours** at lowest settings. Goal is drastic speedup (first milestone < 1 hour; stretch target < 15–30 minutes).
- **Visual Quality Targets (must fix alongside speed):**
  1. Fix **wobbly/unstable face** (~60% of the time) via temporal tracking & landmark/matrix smoothing.
  2. Fix **cartoonish/over-smoothed frames** (~10% of the time) via lightweight detail preservation.
  3. Fix **skin tone mismatch** via fast color/LAB/lighting transfer in `paste_back()`.
  4. Preserve **target eye, nose, lip sizes & face proportions** instead of letting source geometry distort them.
- Refer to `doc/optimisation/OPTIMISATION_REQUIREMENTS.md` and `doc/optimisation/FACE_SWAP_CURRENT_FLOW.md` before planning or implementing optimisation changes.
