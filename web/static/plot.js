// Small canvas helpers for the demo: grey-scale images with markers, and line plots with axes.
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#ccc';

// Draw a h x w array as grey levels (min..max), scaled up by `zoom`. marks: [{pts:[[row, col]], color, kind}]
export function drawImage(canvas, data, h, w, { zoom = 5, marks = [] } = {}) {
  canvas.width = w * zoom; canvas.height = h * zoom;
  const ctx = canvas.getContext('2d');
  let lo = Infinity, hi = -Infinity;
  for (const v of data) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const img = ctx.createImageData(w, h), span = hi - lo || 1;
  for (let i = 0; i < h * w; i++) {
    const g = Math.round(255 * (data[i] - lo) / span);
    img.data.set([g, g, g, 255], i * 4);
  }
  const off = document.createElement('canvas');
  off.width = w; off.height = h; off.getContext('2d').putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, w * zoom, h * zoom);
  for (const m of marks) {
    ctx.strokeStyle = m.color; ctx.lineWidth = 1.5;
    for (const [r, c] of m.pts) {
      const x = (c + 0.5) * zoom, y = (r + 0.5) * zoom;
      ctx.beginPath();
      if (m.kind === 'circle') ctx.arc(x, y, zoom * 1.8, 0, 2 * Math.PI);
      else { ctx.moveTo(x - zoom, y); ctx.lineTo(x + zoom, y); ctx.moveTo(x, y - zoom); ctx.lineTo(x, y + zoom); }
      ctx.stroke();
    }
  }
}

// Line plot. series: [{x:[], y:[], color, width, dash, dots, fill}]; bands: [{x0, x1, color}] shaded spans;
// hlines: [{y, color}]. Returns nothing; axes labelled with xlabel / ylabel.
export function linePlot(canvas, series, { xlabel = '', ylabel = '', bands = [], hlines = [] } = {}) {
  const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth || 600, H = canvas.clientHeight || 240;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const L = 52, R = 12, T = 12, B = 34;
  const xs = series.flatMap(s => s.x), ys = series.flatMap(s => s.y).concat(hlines.map(h => h.y));
  if (!xs.length) return;
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(0, ...ys), y1 = Math.max(...ys);
  if (x1 === x0) x1 = x0 + 1; if (y1 === y0) y1 = y0 + 1;
  y1 += (y1 - y0) * 0.05;
  const px = x => L + (x - x0) / (x1 - x0) * (W - L - R), py = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  ctx.font = '11px ui-monospace, Menlo, monospace'; ctx.fillStyle = css('--mute'); ctx.strokeStyle = css('--line');
  for (const b of bands) { ctx.fillStyle = b.color; ctx.fillRect(px(b.x0), T, Math.max(1, px(b.x1) - px(b.x0)), H - T - B); }
  ctx.fillStyle = css('--mute');
  for (let i = 0; i <= 4; i++) {
    const y = y0 + (y1 - y0) * i / 4, x = x0 + (x1 - x0) * i / 4;
    ctx.beginPath(); ctx.moveTo(L, py(y)); ctx.lineTo(W - R, py(y)); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(+y.toPrecision(3), L - 6, py(y) + 4);
    ctx.textAlign = 'center'; ctx.fillText(+x.toPrecision(3), px(x), H - B + 14);
  }
  ctx.fillText(xlabel, (L + W - R) / 2, H - 4);
  ctx.save(); ctx.translate(12, (T + H - B) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(ylabel, 0, 0); ctx.restore();
  for (const h of hlines) {
    ctx.strokeStyle = h.color; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(L, py(h.y)); ctx.lineTo(W - R, py(h.y)); ctx.stroke(); ctx.setLineDash([]);
  }
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.fillStyle = s.color; ctx.lineWidth = s.width || 1.5; ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    s.x.forEach((x, i) => (i ? ctx.lineTo(px(x), py(s.y[i])) : ctx.moveTo(px(x), py(s.y[i]))));
    ctx.stroke(); ctx.setLineDash([]);
    if (s.dots) s.x.forEach((x, i) => { ctx.beginPath(); ctx.arc(px(x), py(s.y[i]), 3, 0, 2 * Math.PI); ctx.fill(); });
  }
}

// Tracks drawn in a square field (size px); tracks: [[[x, y], ...], ...].
export function drawTracks(canvas, tracks, size = 40, zoom = 9) {
  canvas.width = canvas.height = size * zoom;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#03050a'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  tracks.forEach((t, k) => {
    const hue = (k * 137.5) % 360;
    ctx.strokeStyle = ctx.fillStyle = `hsl(${hue} 90% 62%)`; ctx.lineWidth = 1.6;
    ctx.beginPath();
    t.forEach(([x, y], i) => (i ? ctx.lineTo(x * zoom, y * zoom) : ctx.moveTo(x * zoom, y * zoom)));
    ctx.stroke();
    t.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x * zoom, y * zoom, t.length === 1 ? 3.5 : 2, 0, 2 * Math.PI); ctx.fill(); });
  });
}
export { css };
