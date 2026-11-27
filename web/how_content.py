"""The "How it works" sections of the showcase, written from the fork's own code. Every citation is {file, find}: the
server resolves it to the first line containing `find` and tests/test_web.py fails if a text is no longer there.
"""

SVG_DETECT = """<svg viewBox="0 0 800 150" role="img" aria-label="Detection pipeline: camera frame, baseline subtraction,
wavelet filter, threshold std of Wave.F1, local maxima, sub-pixel PSF fit, localisation precision">
<defs><marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
<path class="arh" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="bx3" x="4" y="40" width="96" height="60" rx="6"/><text class="t" x="52" y="66" text-anchor="middle">frame</text>
<text class="tm" x="52" y="86" text-anchor="middle">ADU - baseline</text>
<path class="ar" d="M100 70H118"/>
<rect class="bx" x="120" y="40" width="120" height="60" rx="6"/><text class="t" x="180" y="66" text-anchor="middle">wavelet</text>
<text class="tm" x="180" y="86" text-anchor="middle">B3-spline, a trous</text>
<path class="ar" d="M240 70H258"/>
<rect class="bx" x="260" y="40" width="120" height="60" rx="6"/><text class="t" x="320" y="66" text-anchor="middle">threshold</text>
<text class="tm" x="320" y="86" text-anchor="middle">std(Wave.F1)</text>
<path class="ar" d="M380 70H398"/>
<rect class="bx" x="400" y="40" width="120" height="60" rx="6"/><text class="t" x="460" y="66" text-anchor="middle">local max</text>
<text class="tm" x="460" y="86" text-anchor="middle">3x3, border</text>
<path class="ar" d="M520 70H538"/>
<rect class="bx" x="540" y="40" width="120" height="60" rx="6"/><text class="t" x="600" y="66" text-anchor="middle">PSF fit</text>
<text class="tm" x="600" y="86" text-anchor="middle">LSQ/MLE/phasor</text>
<path class="ar" d="M660 70H678"/>
<rect class="bx2" x="680" y="40" width="116" height="60" rx="6"/><text class="t" x="738" y="66" text-anchor="middle">x, y, I, sigma</text>
<text class="tm" x="738" y="86" text-anchor="middle">+ precision</text>
</svg>"""

SVG_LAP = """<svg viewBox="0 0 520 250" role="img" aria-label="Augmented LAP cost matrix: rows are tracks then dummy rows,
columns are detections then dummy columns. Top left link costs, top right death diagonal, bottom left birth diagonal,
bottom right zeros">
<text class="tm" x="160" y="18" text-anchor="middle">detections (n)</text>
<text class="tm" x="370" y="18" text-anchor="middle">no detection (m)</text>
<text class="tm" x="22" y="85" text-anchor="middle" transform="rotate(-90 22 85)">tracks (m)</text>
<text class="tm" x="22" y="190" text-anchor="middle" transform="rotate(-90 22 190)">new track (n)</text>
<rect class="bx" x="50" y="30" width="220" height="110"/><text class="t" x="160" y="80" text-anchor="middle">link cost</text>
<text class="tm" x="160" y="100" text-anchor="middle">Mahalanobis + intensity + angle</text>
<rect class="bx3" x="270" y="30" width="200" height="110"/><text class="t" x="370" y="80" text-anchor="middle">death</text>
<text class="tm" x="370" y="100" text-anchor="middle">alt cost on the diagonal</text>
<rect class="bx3" x="50" y="140" width="220" height="100"/><text class="t" x="160" y="185" text-anchor="middle">birth</text>
<text class="tm" x="160" y="205" text-anchor="middle">alt cost on the diagonal</text>
<rect class="bx2" x="270" y="140" width="200" height="100"/><text class="t" x="370" y="185" text-anchor="middle">0</text>
<text class="tm" x="370" y="205" text-anchor="middle">dummy to dummy</text>
</svg>"""

TS = "flika/spt/detection/thunderstorm.py"
UT = "flika/spt/linking/utrack_linker.py"
GL = "flika/spt/linking/greedy_linker.py"
CA = "flika/process/calcium.py"

HOW = [
    {"id": "detect", "title": "Finding molecules: the ThunderSTORM-style detector", "svg": SVG_DETECT,
     "caption": "ThunderSTORMDetector.detect_frame, one frame at a time.",
     "body": """<p><code>spt/detection/thunderstorm.py</code> is a Python re-implementation of the ThunderSTORM ImageJ
pipeline. Each frame has the camera baseline subtracted, is filtered, thresholded and searched for local maxima, and each
candidate is then fitted. The default filter is the <b>wavelet</b> filter: the image is smoothed again and again with
the B3-spline kernel [1, 4, 6, 4, 1]/16, whose taps are spread apart by 2<sup>j</sup> at step j (the
"a trous", with-holes, scheme), separately along rows and columns. The filtered image is the difference between the
last two smoothings, so it keeps spot-sized features and removes the slowly varying background.</p>
<p>The default threshold is the expression <code>std(Wave.F1)</code>. The code stores the filter's output as
<code>F1</code>, so with the default scale of 2 the threshold is the standard deviation of that same filtered image.
Expressions are evaluated with <code>eval</code> restricted to a few NumPy functions and the two images. Candidates are
pixels that equal the maximum of their 3x3 neighbourhood and exceed the threshold (scikit-image
<code>peak_local_max</code>), away from the border. The demo runs a JavaScript copy of this filter and detector.</p>""",
     "cites": [
         {"file": TS, "find": "h = np.array([1.0 / 16, 1.0 / 4, 3.0 / 8, 1.0 / 4, 1.0 / 16])"},
         {"file": TS, "find": "h_upsampled[k * step] = h[k]"},
         {"file": TS, "find": "wavelet = approximation - approx_new"},
         {"file": TS, "find": "self.F1 = wavelet"},
         {"file": TS, "find": "self.threshold_expression = 'std(Wave.F1)'"},
         {"file": TS, "find": 'threshold = eval(expr, {"__builtins__": {}}, safe_namespace)'},
         {"file": TS, "find": "coordinates = peak_local_max("},
         {"file": TS, "find": "filtered = self.image_filter.apply(image)"},
     ]},
    {"id": "fit", "title": "Sub-pixel fitting and localisation precision",
     "body": """<p>Around each candidate a small region is fitted with a pixel-integrated Gaussian (the PSF integrated
over each pixel with <code>erf</code>), by least squares, weighted least squares or Poisson maximum likelihood with a
Levenberg-Marquardt optimiser; radial symmetry, phasor, centroid, elliptical (astigmatic) and multi-emitter fitters are
alternatives. Each localisation gets a precision from the Thompson formula: the PSF variance plus a pixelation term
a<sup>2</sup>/12, divided by the photon count, plus a background term. Least-squares fits are multiplied by 16/9
(Mortensen et al.) and EMCCD data by 2 for the excess noise of the gain register. Post-processing classes correct drift
by cross-correlation, merge repeated blinks of one molecule, filter by density and remove duplicates.</p>""",
     "cites": [
         {"file": TS, "find": "def _integrated_gaussian_value(jj, ii, x0, y0, sigma, intensity, offset):"},
         {"file": TS, "find": "def _fit_integrated_gaussian_mle(roi, row_offset, col_offset,"},
         {"file": TS, "find": "def _fit_radial_symmetry(roi, row_offset, col_offset):"},
         {"file": TS, "find": "def _fit_phasor(roi, row_offset, col_offset):"},
         {"file": TS, "find": "sa2 = s * s + a * a / 12.0"},
         {"file": TS, "find": "variance *= 16.0 / 9.0"},
         {"file": TS, "find": "variance *= 2.0"},
         {"file": TS, "find": "class DriftCorrector:"},
         {"file": TS, "find": "class MolecularMerger:"},
     ]},
    {"id": "greedy", "title": "Linking, simple version: greedy nearest neighbour",
     "body": """<p><code>greedy_linker.py</code> goes through the frames in order. Every localisation not yet used starts
a track; the track then looks in the next frame for the nearest unused localisation closer than
<code>max_distance</code>, and if there is none, in the frame after that, up to <code>max_gap</code> skipped frames. The
first frame with a close enough point wins and the search continues from that point, so a track is a single chain and
each localisation belongs to exactly one track. "Greedy" means the choice is never revisited: an early track can take a
point that would have suited a later one better. The demo's tracking tab runs a JavaScript copy of this function.</p>""",
     "cites": [
         {"file": GL, "find": "for dt in range(1, max_gap + 2):"},
         {"file": GL, "find": "valid = dists < max_distance"},
         {"file": GL, "find": "best = candidate_local[np.argmin(dists)]"},
         {"file": GL, "find": "break  # found connection, continue from new point"},
     ]},
    {"id": "utrack", "title": "Linking, full version: U-Track with Kalman prediction", "svg": SVG_LAP,
     "caption": "The augmented cost matrix solved for every frame pair (m tracks, n detections).",
     "body": """<p><code>utrack_linker.py</code> follows the U-Track approach: instead of choosing one link at a time, it
solves a linear assignment problem (LAP) for all tracks and detections of a frame at once with SciPy's
<code>linear_sum_assignment</code>. Each track carries a bank of Kalman filters for Brownian, linear and confined motion
whose predictions are combined by model probability (the default <code>'mixed'</code> motion model). The cost of linking a track to a detection is the squared Mahalanobis distance from that
prediction, plus a term for the change in intensity (|log(I2/I1)|) and one for turning away from the track's
direction. Two dummy blocks let a track end ("death") or a detection start a new track ("birth") at an alternative cost
taken from the 90th percentile of the real costs times 1.05; a link is kept only if it is cheaper than that.</p>
<p>Tracking runs forward, backward and forward again, then a second LAP closes gaps between track segments and detects
merges and splits; tracks shorter than <code>min_track_length</code> are dropped, and a post-tracking analysis computes
the ensemble MSD and counts tracks by motion regime (Brownian, linear, confined or mixed).</p>""",
     "cites": [
         {"file": UT, "find": "- Multi-round tracking (Forward-Reverse-Forward)"},
         {"file": UT, "find": "cost_matrix = np.full((total, total), big_val, dtype=np.float64)"},
         {"file": UT, "find": "mahal = float(dx @ S_inv @ dx)"},
         {"file": UT, "find": "intensity_cost = abs(np.log(det_intensities[j] / I1))"},
         {"file": UT, "find": "angle_cost = (1.0 - cos_theta) * speed"},
         {"file": UT, "find": "cost_matrix[i, n_dets + i] = alt_cost"},
         {"file": UT, "find": "row_ind, col_ind = linear_sum_assignment(cost_matrix)"},
         {"file": UT, "find": "if cost_matrix[r, c] < alt_cost:"},
         {"file": UT, "find": "tracks = self._close_gaps(locs, tracks, frame_indices,"},
     ]},
    {"id": "features", "title": "From tracks to diffusion and motion classes",
     "body": """<p>The mean squared displacement (MSD) of a track at lag k is the average of the squared distance between
positions k frames apart; by default lags run up to a quarter of the track length (at least 2). For free diffusion in two
dimensions MSD = 4Dt, so <code>fit_msd_linear</code> fits a straight line to the first ten lags and divides the slope by
4. Ensemble MSDs weight each track by its number of displacement pairs. The feature calculator adds geometric features
(radius of gyration and its asymmetry from the gyration tensor, fractal dimension, straightness), kinematic and nearest
neighbour features, and <code>SPTClassifier</code> labels tracks as mobile, confined or trapped with Box-Cox
normalisation, PCA and an RBF-kernel SVM.</p>""",
     "cites": [
         {"file": "flika/utils/msd.py", "find": "max_lag = max(n // 4, 2)"},
         {"file": "flika/utils/msd.py", "find": "displacements = positions[lag:] - positions[:-lag]"},
         {"file": "flika/utils/msd.py", "find": "fit_n = min(len(lags), 10)"},
         {"file": "flika/utils/msd.py", "find": "D = coeffs[0] / (2.0 * ndim)"},
         {"file": "flika/spt/features/geometric.py",
          "find": "asymmetry_value = -math.log(1 - (asymmetry_numerator / asymmetry_denominator))"},
         {"file": "flika/spt/classification/svm_classifier.py",
          "find": "using a pipeline of Box-Cox normalisation, PCA dimensionality reduction,"},
     ]},
    {"id": "calcium", "title": "Calcium imaging: dF/F and transients",
     "body": """<p><code>process/calcium.py</code> keeps its analysis in plain functions, separate from the Qt dialog.
<code>compute_dff</code> divides the change from a baseline F0 by F0, where F0 is the mean, median or 10th percentile of
the baseline frames (the dialog's default is the first 10). <code>detect_calcium_events</code> estimates the noise as the
standard deviation of the first 10% of the dF/F trace, marks frames above <i>threshold</i> times that value, and turns
each connected run into an event if it lasts at least <code>min_duration</code> frames and starts at least
<code>min_interval</code> frames after the previous accepted event ended. Each event reports its peak, amplitude, rise
and decay times and area (trapezoid rule); <code>compute_calcium_stats</code> averages them. The demo's calcium tab runs
these functions in JavaScript.</p>""",
     "cites": [
         {"file": CA, "find": "return (trace - F0) / F0"},
         {"file": CA, "find": "n_quiet = max(3, n // 10)"},
         {"file": CA, "find": "labeled, n_events = ndimage.label(above)"},
         {"file": CA, "find": "if events and (start - events[-1]['end']) < min_interval:"},
         {"file": CA, "find": "area = float(_trapz(trace[start:end + 1]))"},
     ]},
    {"id": "simulate", "title": "Simulated microscopy data with ground truth",
     "body": """<p>The simulation package builds test data whose answer is known. <code>SimulationEngine.run</code> goes
from a structure (beads, filaments, cells, organelles) through fluorophore labelling and photophysics, a PSF model,
particle dynamics (Brownian, directed, confined, anomalous) and the optics of the chosen modality to a camera model,
and returns the image stack with a ground-truth dictionary: positions per frame, trajectories as a track table and
the true diffusion coefficient. The camera model converts photons to electrons with the quantum efficiency, adds
Poisson shot noise, gamma-distributed EM gain for EMCCDs, dark current and Gaussian read noise, then scales to ADU
with gain and offset and clips to the bit depth. Benchmarks compare detectors and linkers against this ground truth.</p>""",
     "cites": [
         {"file": "flika/simulation/engine.py", "find": "Pipeline: Structure -> Fluorophore labeling -> PSF -> Dynamics ->"},
         {"file": "flika/simulation/engine.py", "find": "gt['track_dict'] = trajectories_to_track_dict("},
         {"file": "flika/simulation/noise.py", "find": "electrons = photons * config.quantum_efficiency"},
         {"file": "flika/simulation/noise.py", "find": "amplified[mask] = np.random.gamma("},
         {"file": "flika/simulation/noise.py", "find": "adu = electrons * config.gain + config.baseline"},
     ]},
    {"id": "ai-safety", "title": "Guard rails for AI-generated code",
     "body": """<p>The Claude-based tools (Live Session, Script Assistant, Plugin Generator) share
<code>ai/safety.py</code>. Its settings default to conservative values: no file writes, network, subprocesses or OS
access, and approval required. Before code from the Live Session or Script Assistant runs,
<code>check_code_safety</code> searches its text with regular expressions grouped by category (for example
<code>subprocess</code>, <code>os.system(</code>, <code>open(..., 'w')</code>, <code>requests</code>,
<code>eval(</code>); any match in a category that is not allowed blocks the code until the user approves it, and an
approval is remembered for the rest of the session. These are text patterns: they flag the obvious ways of doing these
things rather than proving code safe.</p>
<p>The Plugin Generator adds a summary of the policy to the model's instructions and checks the returned plugin's
<i>structure</i> with Python's <code>ast</code> module: a plugin class, a module-level instance, <code>gui()</code>
calling <code>gui_reset()</code>, and <code>__call__</code> calling <code>self.start()</code> and returning
<code>self.end()</code>. A missing instance or <code>start()</code> is added automatically and the code is checked
again.</p>""",
     "cites": [
         {"file": "flika/ai/safety.py", "find": "_KEY_ALLOW_NETWORK: False,"},
         {"file": "flika/ai/safety.py", "find": "(r'\\bsubprocess\\b', \"subprocess module\"),"},
         {"file": "flika/ai/safety.py", "find": "if re.search(regex, code):"},
         {"file": "flika/ai/safety.py", "find": "_session_approved.update(warnings)"},
         {"file": "flika/ai/live_session.py", "find": "is_safe, warnings = _check_code_safety(code)"},
         {"file": "flika/ai/plugin_generator.py", "find": "system += \"\\n\\n\" + get_policy_summary()"},
         {"file": "flika/ai/plugin_generator.py", "find": "tree = ast.parse(code)"},
         {"file": "flika/ai/plugin_generator.py", "find": "code = self._fix_missing_instance(code)"},
     ]},
]
