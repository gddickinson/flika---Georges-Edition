"""Web interface tests: every exported endpoint answers, the static build is complete, the JS ports match the Python
fixture, and nothing private (e-mail addresses, home paths) is exported.

Run: python -m pytest -q tests/test_web.py
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from web.app import STATIC, STATIC_ENDPOINTS, app  # noqa: E402

client = TestClient(app)


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200 and "static/main.js" in r.text


@pytest.mark.parametrize("path", STATIC_ENDPOINTS)
def test_endpoint(path):
    r = client.get("/api" + path)
    assert r.status_code == 200, r.text
    assert r.json() is not None


def test_static_build(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_static
    build_static.build(tmp_path / "site")
    assert (tmp_path / "site" / "index.html").read_text().count("APP_STATIC") == 1
    for path in STATIC_ENDPOINTS:
        assert (tmp_path / "site" / "api" / (path.strip("/") + ".json")).exists()


def test_static_assets_referenced_exist():
    html = (STATIC / "index.html").read_text()
    for name in ("style.css", "main.js"):
        assert f"static/{name}" in html and (STATIC / name).exists()


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_js_engine():
    tests = sorted(STATIC.glob("*.test.mjs"))
    for t in tests:
        r = subprocess.run(["node", str(t)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr


# --- showcase-specific -------------------------------------------------------------------------------------------
from web import codebase, project  # noqa: E402


def test_web_app_does_not_import_flika():
    assert "flika" not in sys.modules and "qtpy" not in sys.modules


def test_how_citations_resolve():
    secs = client.get("/api/how").json()
    assert len(secs) == len(project.HOW)
    for s in secs:
        assert s["cites"]
        for c in s["cites"]:
            assert c["line"] > 0 and c["find"] in c["code"]


def test_tree_excludes_web_files():
    paths = [f["path"] for f in client.get("/api/tree").json()["files"]]
    assert "flika/spt/detection/thunderstorm.py" in paths
    assert not any(p.startswith(("web/", "tests/", "scripts/", "site/", ".venv")) for p in paths)
    assert not any("__pycache__" in p for p in paths)
    f = client.get("/api/tree").json()["files"][0]
    body = client.get("/api/file/" + f["id"]).json()
    assert body["path"] == f["path"] and isinstance(body["text"], str)
    assert client.get("/api/file/nope").status_code == 404


def test_info_counts_are_real():
    info = client.get("/api/info").json()
    tree = client.get("/api/tree").json()
    assert info["files"] == len(tree["files"]) and info["lines"] > 0
    n_py = sum(1 for f in tree["files"] if f["lang"] == "Python" and f["path"].startswith("flika/"))
    assert info["tiles"][0] == [n_py, "Python modules in flika/"]


def test_no_email_or_home_paths_exported():
    texts = [f["text"] for f in client.get("/api/corpus").json()]
    assert not any(codebase.EMAIL.search(t) for t in texts)
    text = "\n".join(texts)
    assert "<email removed>" in text
    # only the placeholder paths of the docs (/Users/me/..., C:\Users\myname) may appear
    assert not re.search(r"/Users/(?!me/)[A-Za-z]|C:\\Users\\(?!myname)[A-Za-z]", text)
    assert codebase.redact("x a.b@example.org y git@github.com:o/r.git") == ("x <email removed> y git@github.com:o/r.git", 1)


def test_demo_fixture_cases():
    d = client.get("/api/demo").json()
    assert len(d["detection"]) >= 3 and len(d["linking"]) >= 3 and len(d["calcium"]) >= 3
    for c in d["detection"]:
        assert len(c["image"]) == c["h"] * c["w"] and c["peaks"]


def test_demo_fixture_is_current():
    """engines.test.mjs checks the JS against this file: it must still be what flika's Python functions produce."""
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_demo_fixture
    saved = json.loads((ROOT / "tests" / "fixtures" / "demo_cases.json").read_text())
    fresh = json.loads(json.dumps(make_demo_fixture.make()))
    for kind in ("detection", "linking", "calcium"):
        assert fresh[kind] == saved[kind], kind


def test_files_under_500_lines():
    for p in [*ROOT.glob("web/**/*.py"), *ROOT.glob("web/static/*.js"), *ROOT.glob("web/static/*.css"),
              *ROOT.glob("scripts/*.py"), ROOT / "tests" / "test_web.py"]:
        assert len(p.read_text().splitlines()) < 500, p
