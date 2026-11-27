# Session log

## 2026-11-27: showcase web site and GitHub Pages
- Added the house-style showcase in `web/` (FastAPI, port 8268 via `run_web.py`): Home with real counts, Code explorer
  (303 files, e-mail addresses redacted), How it works (8 sections cited to file and line: ThunderSTORM detection,
  fitting/precision, greedy and U-Track linking, MSD/classification, calcium, simulation, AI code-safety checks),
  Demo, About (credits upstream flika-org/flika and its authors).
- Demo: JavaScript ports of the wavelet filter + local-maximum detector, the greedy linker + MSD fit and the calcium
  dF/F + event functions, checked against outputs of flika's own Python (`scripts/make_demo_fixture.py`, 11 cases).
- Static export (`scripts/build_static.py`, about 7 MB) and `.github/workflows/pages.yml`; `tests/test_web.py`.
- `setup.py` `find_packages` now excludes `web`, `tests`, `scripts`; the hatchling wheel already ships only `flika/`.
- Created `INTERFACE.md` (navigation map).
