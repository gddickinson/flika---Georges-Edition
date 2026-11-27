"""Project-specific content for the flika (George's Edition) showcase: title, what the explorer leaves out, home-page
tiles, About (crediting upstream flika-org/flika), and the demo's fixture endpoint. The "How it works" sections live in
web/how_content.py (claims cited to a file + a text that must occur on the cited line; resolved and checked by tests).

The web app never imports the flika package (PyQt); everything here is read from the source tree.
"""
import json
from pathlib import Path

from fastapi import FastAPI

from .how_content import HOW  # noqa: F401  (re-exported for web/app.py)

TITLE = "flika: George's Edition"
REPO = "flika---Georges-Edition"
PORT = 8268
KICKER = "Python · PyQt · microscopy image analysis"
DESCRIPTION = ("A fork of flika, the interactive image-processing program for biologists, extended for "
               "super-resolution localisation (SMLM), single-particle tracking, calcium imaging, microscopy "
               "simulation and AI-assisted analysis.")
DEMO = {"title": "Detect, track, measure",
        "blurb": "Wavelet spot detection, greedy particle linking with MSD diffusion fits, and calcium dF/F event "
                 "detection, running in your browser as JavaScript ports checked against flika's own Python "
                 "functions."}

EXCLUDE = ("web/*", "scripts/*", "tests/*", "run_web.py", "requirements-web.txt", ".github/workflows/pages.yml",
           "docs/*", "SESSION_LOG.md", "INTERFACE.md", "*~", ".DS_Store", "*.pyc", "*.nbc", "*.nbi")
VENDORED = ()
NOT_CODE = ("Markdown", "Text", "reStructuredText", "XML", "JSON", "YAML", "INI")

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "demo_cases.json"


def tiles(shown):
    py = [f for f in shown if f["lang"] == "Python" and f["path"].startswith("flika/")]
    tests = [f for f in py if f["path"].startswith("flika/tests/test_")]
    spt = [f for f in py if f["path"].startswith("flika/spt/")]
    proc = [f for f in py if f["path"].startswith("flika/process/") and not f["path"].endswith("__init__.py")]
    return [[len(py), "Python modules in flika/"], [len(proc), "image-processing modules"],
            [len(spt), "files in the SPT package"], [len(tests), "test files"]]


ABOUT = {
    "port": PORT,
    "what": """<p><b>flika</b> is an interactive image-processing program for biologists written in Python, created by
Kyle Ellefsen and Brett Settle (<a href="https://github.com/flika-org/flika">flika-org/flika</a>,
<a href="http://flika-org.github.io">flika-org.github.io</a>). This repository is George Dickinson's fork. It keeps the
flika window, ROI and plugin model and adds, among other things, a ThunderSTORM-style localisation pipeline, greedy and
U-Track particle linkers with trajectory features and an SVM motion classifier, calcium-imaging, FRAP and FRET
analysis, a microscopy simulator with ground truth, and Claude-based assistants with code-safety checks
(see <a href="#/how">How it works</a> and README.rst for the full list).</p>
<p>The fork's git history contains the upstream history: most commits are by the original authors.</p>""",
    "needs": ["Python 3.10 or newer (pyproject.toml), developed on 3.12 with PyQt6 via qtpy (PyQt5 also works).",
              "numpy, scipy, pandas, scikit-image, scikit-learn, pyqtgraph, tifffile and the other packages listed in "
              "pyproject.toml; optional extras for AI (<code>anthropic</code>), GPU (<code>cupy</code>), tracking "
              "(<code>trackpy</code>), segmentation (cellpose, stardist, micro_sam) and more file formats.",
              "A desktop session: flika is a Qt window application, not a web service."],
    "run": ["<code>pip install -e .</code> in a clone (extras such as <code>pip install -e \".[ai]\"</code> or "
            "<code>\".[spt]\"</code>), then run <code>flika</code>, or from Python "
            "<code>from flika import *; start_flika()</code>.",
            "Tests: <code>python -m pytest flika/tests</code> (they need pytest-qt and a display)."],
    "credits": ["flika: Kyle Ellefsen, Brett Settle and Kevin Tarhan (original authors, AUTHORS.rst), and the "
                "flika-org contributors; upstream repository "
                "<a href=\"https://github.com/flika-org/flika\">github.com/flika-org/flika</a>.",
                "Fork: George Dickinson, with AI-assisted code generation by Claude (Anthropic), as AUTHORS.rst and "
                "CLAUDE.md state.",
                "Methods the fork re-implements, as named in its own docstrings: ThunderSTORM (Ovesny et al., "
                "Bioinformatics 2014), U-Track LAP linking and gap closing (Jaqaman), Thompson / Mortensen "
                "localisation precision, radial symmetry (Parthasarathy 2012), phasor fitting (Martens 2018).",
                "Several SPT modules state that they were ported from flika plugins (spt_batch_analysis, "
                "locsAndTracksPlotter, thunderstorm_python, pynsight)."],
    "licence": "MIT (see LICENSE): copyright Kyle Ellefsen 2015-2017, plus a line for the fork's modifications "
               "2024-2026.",
    "site": "E-mail addresses that occur in the files are shown as &lt;email removed&gt; on this site.",
}

EXTRA_ENDPOINTS = ["/demo"]


def register(app: FastAPI):
    @app.get("/api/demo")
    def demo():
        """Fixture cases for the demo: inputs plus the outputs of flika's Python functions
        (tests/fixtures/demo_cases.json, written by scripts/make_demo_fixture.py)."""
        return json.loads(FIXTURE.read_text())
