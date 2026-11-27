"""Write tests/fixtures/demo_cases.json: inputs and the outputs of flika's own Python functions for the web demo.

The JavaScript ports in web/static/spt_engine.js and calcium_engine.js are checked against this file
(web/static/engines.test.mjs), and the demo page shows the same comparison live in the browser.

The functions are taken from the flika source files themselves (parsed with `ast`, only the named top-level
functions/classes are executed), so the PyQt application is never imported. Needs numpy, scipy and scikit-image
(flika's own dependencies), not the web requirements.

Run: python scripts/make_demo_fixture.py          (rewrites the fixture)
     python scripts/make_demo_fixture.py --check  (exit 1 if the saved fixture is out of date)
"""
import argparse
import ast
import json
import logging
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "demo_cases.json"


def load(rel, names, **extra):
    """Execute only the named top-level definitions of a flika source file; return them as a dict."""
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Assign)) and (
        getattr(n, "name", None) in names
        or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.startswith("_DEFAULT") for t in n.targets)))]
    missing = set(names) - {getattr(n, "name", None) for n in keep}
    if missing:
        raise KeyError(f"{rel}: not found {sorted(missing)}")
    ns = {"np": np, "math": math, "deque": deque, "logger": logging.getLogger("flika-fixture"), **extra}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(ROOT / rel), "exec"), ns)
    return {n: ns[n] for n in names}


def spots_image(rng, h=64, w=64, n=12, sigma=1.3, photons=260.0, bg=20.0, margin=6):
    """Gaussian spots on a flat background with Poisson noise (integers)."""
    ys = rng.uniform(margin, h - margin, n)
    xs = rng.uniform(margin, w - margin, n)
    yy, xx = np.mgrid[0:h, 0:w]
    lam = np.full((h, w), bg)
    for y, x in zip(ys, xs):
        lam += photons / (2 * np.pi * sigma ** 2) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2))
    img = rng.poisson(lam).astype(int)
    return img, [[round(float(y), 3), round(float(x), 3)] for y, x in zip(ys, xs)]


def detection_cases():
    from scipy import ndimage
    from skimage.feature import peak_local_max
    ts = load("flika/spt/detection/thunderstorm.py",
              ["BaseFilter", "WaveletFilter", "compute_threshold_expression", "_remove_border_detections",
               "BaseDetector", "LocalMaximumDetector"],
              ndimage=ndimage, peak_local_max=peak_local_max, _HAS_SKIMAGE=True)
    out = []
    for seed, n, photons, scale, expr in [(1, 12, 260.0, 2, "std(Wave.F1)"), (2, 20, 180.0, 2, "2*std(Wave.F1)"),
                                          (3, 8, 400.0, 3, "1.5*std(Wave.F1)"), (4, 15, 120.0, 1, "std(Wave.F1)")]:
        img, truth = spots_image(np.random.default_rng(seed), n=n, photons=photons)
        filt = ts["WaveletFilter"](scale=scale, order=3)
        f1 = filt.apply(img)
        thr = ts["compute_threshold_expression"](img, f1, expr, filter_obj=filt)
        peaks = ts["LocalMaximumDetector"]().detect(f1, thr)
        out.append({"name": f"{n} spots, {photons:g} photons, scale {scale}, threshold {expr}",
                    "h": img.shape[0], "w": img.shape[1], "image": img.ravel().tolist(), "truth": truth,
                    "scale": scale, "expression": expr, "factor": float(expr.split("*")[0]) if "*" in expr else 1.0,
                    "threshold": float(thr), "f1_sum": float(f1.sum()), "f1_abs_sum": float(np.abs(f1).sum()),
                    "f1_sample": [float(v) for v in f1.ravel()[::97]],
                    "peaks": [[int(r), int(c)] for r, c in peaks]})
    return out


def brownian_locs(rng, n=8, frames=30, D=0.6, size=40.0, p_miss=0.1):
    """[frame, x, y] rows of n random walks (step std sqrt(2 D) per axis), some detections dropped."""
    rows = []
    for _ in range(n):
        start = rng.integers(0, frames // 3)
        length = rng.integers(frames // 2, frames - start + 1)
        p = rng.uniform(5, size - 5, 2)
        for f in range(start, start + length):
            if rng.random() >= p_miss:
                rows.append([int(f), round(float(p[0]), 4), round(float(p[1]), 4)])
            p = p + rng.normal(0, math.sqrt(2 * D), 2)
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def linking_cases():
    gl = load("flika/spt/linking/greedy_linker.py",
              ["link_particles", "_extend_track_iterative", "_compute_stats", "_empty_stats"])
    msd = load("flika/utils/msd.py", ["msd_single_track", "msd_ensemble", "fit_msd_linear"])
    out = []
    for seed, n, D, maxd, gap in [(11, 8, 0.6, 5.0, 1), (12, 12, 1.5, 4.0, 2), (13, 6, 0.3, 3.0, 0)]:
        locs = brownian_locs(np.random.default_rng(seed), n=n, D=D)
        tracks, stats = gl["link_particles"](np.array(locs, float), max_distance=maxd, max_gap=gap, min_track_length=1)
        tracks = [[int(i) for i in t] for t in tracks]
        long_ = {k: np.array([locs[i][1:3] for i in t]) for k, t in enumerate(tracks) if len(t) >= 4}
        per = {}
        for k, pos in long_.items():
            lags, m, c = msd["msd_single_track"](pos)
            per[str(k)] = {"lags": lags.tolist(), "msd": m.tolist(), "counts": c.tolist(),
                           "D": msd["fit_msd_linear"](lags, m)}
        lags, mean, sem = msd["msd_ensemble"](long_)
        out.append({"name": f"{n} walkers, D={D} px^2/frame, max distance {maxd}, max gap {gap}",
                    "D_true": D, "max_distance": maxd, "max_gap": gap, "locs": locs, "tracks": tracks,
                    "msd": per, "ensemble": {"lags": lags.tolist(), "mean": mean.tolist(), "sem": sem.tolist(),
                                             "D": msd["fit_msd_linear"](lags, mean)}})
    return out


def calcium_trace(rng, n=300, f0=100.0, noise=2.0, events=((60, 0.8), (140, 0.5), (150, 0.6), (230, 1.2)), tau=12.0):
    t = np.arange(n)
    f = np.full(n, f0)
    for t0, amp in events:
        f += np.where(t >= t0, f0 * amp * np.exp(-(t - t0) / tau), 0.0)
    return np.round(f + rng.normal(0, noise, n), 4)


def calcium_cases():
    from scipy import ndimage
    ca = load("flika/process/calcium.py", ["compute_dff", "detect_calcium_events", "compute_calcium_stats"],
              ndimage=ndimage)
    out = []
    for seed, noise, method, thr, mind, mini in [(21, 2.0, "mean", 2.0, 3, 5), (22, 4.0, "median", 3.0, 3, 5),
                                                (23, 6.0, "percentile", 2.0, 5, 10), (24, 3.0, "mean", 5.0, 2, 1)]:
        trace = calcium_trace(np.random.default_rng(seed), noise=noise)
        dff = ca["compute_dff"](trace, baseline_frames=slice(0, 30), baseline_method=method)
        ev = ca["detect_calcium_events"](dff, threshold=thr, min_duration=mind, min_interval=mini)
        st = ca["compute_calcium_stats"](ev)
        st = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in st.items()}
        out.append({"name": f"noise {noise:g}, {method} baseline, threshold {thr:g} x std, min duration {mind}, "
                            f"min interval {mini}",
                    "trace": trace.tolist(), "baseline_frames": 30, "method": method, "threshold": thr,
                    "min_duration": mind, "min_interval": mini, "dff": dff.tolist(), "events": ev, "stats": st})
    return out


def make():
    import scipy
    import skimage
    return {"generated_with": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-image": skimage.__version__},
            "detection": detection_cases(), "linking": linking_cases(), "calcium": calcium_cases()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data = make()
    text = json.dumps(data, separators=(",", ":"))
    if a.check:
        same = json.loads(FIXTURE.read_text()) == json.loads(text)
        print("fixture up to date" if same else "fixture differs")
        sys.exit(0 if same else 1)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(text)
    print(f"wrote {FIXTURE.relative_to(ROOT)} ({FIXTURE.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
