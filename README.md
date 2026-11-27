# flika --- George's Edition

A fork of [FLIKA](https://github.com/flika-org/flika) (the Python/Qt scientific imaging environment) extended for super-resolution microscopy, single-particle tracking, calcium imaging, FRAP, spectral unmixing, microscopy simulation, and 4D data.

## What's different in this fork

This edition adds a built-in Claude integration ecosystem:

- **Claude Live Session** — agentic tool-use for interactive analysis.
- **Script Assistant** — multi-turn AI chat for scripting help.
- **Plugin Generator** — generates FLIKA plugins from natural-language descriptions.

The fork also ships explicit **safety scaffolding for AI-generated scientific code**: AST-based validation of generated plugins, regex pattern detection for dangerous code, session-level approval gates, and an explicit Claude safety-policy layer.

See [`CLAUDE.md`](./CLAUDE.md) for Claude collaboration notes and [`INTERFACE.md`](./INTERFACE.md) when present for a navigation map of modules.

## Web showcase

A read-only showcase of this fork (code explorer, "How it works" cited to the source, and an in-browser demo of spot
detection, particle linking + MSD and calcium event detection, checked against flika's own Python) is published at
**https://gddickinson.github.io/flika---Georges-Edition/**. It does not run the PyQt application.

Run it locally (port 8268):

```bash
pip install -r requirements-web.txt
python run_web.py            # http://127.0.0.1:8268
python -m pytest -q tests/test_web.py
python scripts/build_static.py --out site   # the static copy that GitHub Pages serves
```

The web code lives in `web/`, `scripts/` and `tests/test_web.py` and is not part of the `flika` package or wheel.
`.github/workflows/pages.yml` rebuilds the site on every push to `master`.

![Demo: spot detection](docs/img/demo.png)

---
*Built with AI assistance from [Claude (Anthropic)](https://claude.com/).*
