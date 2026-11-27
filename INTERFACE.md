# INTERFACE: flika (George's Edition) navigation map

Start here. The desktop application is the `flika/` package (PyQt via qtpy); the showcase web site is a separate,
self-contained layer (`web/`, `scripts/`, `tests/test_web.py`) that reads the source tree and never imports `flika`.

## The flika package (`flika/`)
| Path | Purpose |
|---|---|
| `flika.py`, `app/application.py` | Entry point (`flika` console script -> `flika.flika:exec_`; `start_flika()`), main window |
| `global_vars.py`, `logger.py`, `window.py`, `roi.py`, `tracefig.py` | Shared state/settings, logging, image window, ROIs, trace plots |
| `app/` | Main-window pieces: plugin manager, script editor/terminal, settings editor, ROI manager, doc browser, macro recorder, dependency checker |
| `core/undo.py` | Undo/redo for processing operations |
| `process/` | Image-processing operations (filters, binary, stacks, math, file I/O, background subtraction, alignment, calcium, FRAP, FRET, colocalisation, spectral unmixing, deconvolution, morphometry, segmentation, watershed, SPT entry, overlays) |
| `spt/` | Single-particle tracking: `detection/` (ThunderSTORM pipeline, U-Track detector, astigmatic PSF, drift), `linking/` (greedy, U-Track LAP + Kalman, trackpy adapter), `features/`, `classification/svm_classifier.py`, `batch/`, `io/` |
| `simulation/` | Synthetic microscopy data with ground truth: engine, structures, fluorophores, PSF, optics, dynamics, camera noise, benchmarks/evaluation |
| `ai/` | Claude-based Live Session, Script Assistant, Plugin Generator, `safety.py` (code-safety checks), denoiser, classifiers, localiser, segmentation, model zoo |
| `viewers/` | Track overlay/windows, diffusion and flower plots, channel compositor, figure composer, SPT control panels |
| `io/`, `interop/`, `camera/`, `optics/` | Format registry + lazy loading, napari/ImageJ/OME bridges, camera acquisition, PSF models |
| `utils/` | `BaseProcess` (process/GUI base class), `msd.py`, `ndim.py` (`per_plane`), fitting, clustering, misc |
| `tests/` | pytest suite (needs pytest-qt and a display) |
| `docs/` | Sphinx documentation sources |

## Web showcase (not shipped in the wheel)
| File | Purpose |
|---|---|
| `run_web.py` | `uvicorn web.app:app` on http://127.0.0.1:8268 (local only) |
| `requirements-web.txt` | Pinned web/test packages (fastapi, httpx, pytest, uvicorn) |
| `web/app.py` | FastAPI app: `/api/info`, `/tree`, `/file/{id}`, `/corpus`, `/vendored`, `/how`, `/about`, `/demo`; `STATIC_ENDPOINTS` |
| `web/codebase.py` | Repo scanner (`scan`, `language`, `summary`, `redact` e-mail addresses, `find_line`) |
| `web/project.py` | Title, excludes, home tiles (`tiles`), `ABOUT` (credits upstream flika-org/flika), `/api/demo` |
| `web/how_content.py` | `HOW`: "How it works" sections, each claim cited to `{file, find}` (resolved to a line, checked by tests) |
| `web/static/` | Kit (`core.js` router/`api()`/`isStatic()`, `static_api.js`, `style.css`), pages (`home.js`, `code.js` + `highlight.js`, `how.js`, `demo.js` + `demo_detect.js`/`demo_track.js`/`demo_calcium.js`), `plot.js`, `demo_sim.js` |
| `web/static/spt_engine.js`, `calcium_engine.js` | JavaScript ports: wavelet filter, threshold, local maxima, greedy linker, MSD + linear fit; dF/F, calcium events, stats |
| `web/static/verify.js`, `*.test.mjs` | Compare the ports with the Python fixture (Node tests and the demo's live badge) |
| `scripts/make_demo_fixture.py` | Runs flika's own functions (extracted with `ast`, no Qt import) -> `tests/fixtures/demo_cases.json` |
| `scripts/build_static.py` | Exports every `STATIC_ENDPOINTS` path to `site/api/*.json` for GitHub Pages |
| `scripts/screenshots.py` | Playwright smoke test (console errors, failed requests, phone overflow), PNGs to `docs/img/` |
| `tests/test_web.py` | Endpoints, static build, citations, no e-mails/home paths exported, fixture current, JS tests, < 500 lines |
| `.github/workflows/pages.yml` | On push to master (public repo): tests, build, deploy to Pages |

Flow: browser -> `core.api()` -> FastAPI (`web/app.py`) or, on Pages, `static_api.js` -> `site/api/*.json`.
