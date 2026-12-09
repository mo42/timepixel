// Regions in the time x theme grid: automatic spot detection, a magic wand, outlines,
// and live descriptions. Everything works on the grid that is on screen
// (rows x visible months), so a region's outline follows the pixels exactly.
//
// Spot detection is a multi-scale scan statistic. Smoothed counts O in a fine
// window are compared with the counts E expected from the theme's share in the
// same rows over a 4x wider time window, giving the Poisson log-likelihood ratio
// LLR = O ln(O/E) - (O - E) and the excess ratio O/E. Local maxima of the LLR are
// seeds. Like a magic wand, each seed grows into the connected area whose excess
// stays above `threshold` x its peak excess. The strongest non-overlapping regions
// are kept. Time smoothing ignores data outside the collection rather than
// reflecting it, so a field still emerging at the right edge counts as excess.

const CONTEXT = 4;
const MIN_LLR = 15;
const MIN_RATIO = 1.25;

// Gaussian kernel normalised to sum 1.
function kernel(sigma) {
  const r = Math.max(1, Math.ceil(sigma * 3)), k = new Float32Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) sum += (k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)));
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  return { r, k };
}

// Along rows (the theme axis), mirrored at the ends.
function smoothRows(A, rows, cols, sigma) {
  const { r, k } = kernel(sigma), out = new Float32Array(A.length);
  for (let i = 0; i < rows; i++) {
    for (let j = -r; j <= r; j++) {
      let ii = i + j;
      if (ii < 0) ii = -ii - 1; else if (ii >= rows) ii = 2 * rows - ii - 1;
      ii = Math.min(rows - 1, Math.max(0, ii));
      const w = k[j + r], src = ii * cols, dst = i * cols;
      for (let c = 0; c < cols; c++) out[dst + c] += w * A[src + c];
    }
  }
  return out;
}

// Along time, zero outside the collection.
function smoothCols(A, rows, cols, sigma) {
  const { r, k } = kernel(sigma), out = new Float32Array(A.length);
  for (let i = 0; i < rows; i++) {
    const base = i * cols;
    for (let c = 0; c < cols; c++) {
      let s = 0;
      const lo = Math.max(-r, -c), hi = Math.min(r, cols - 1 - c);
      for (let j = lo; j <= hi; j++) s += k[j + r] * A[base + c + j];
      out[base + c] = s;
    }
  }
  return out;
}

function smooth1d(v, sigma) {             // the same along time, for a single row
  return smoothCols(v, 1, v.length, sigma);
}

/** LLR and excess ratio for every (row, month). H: rows x M counts, N: papers per month. */
function excess(H, N, rows, M, sr, st) {
  const Hs = smoothRows(H, rows, M, sr);
  const O = smoothCols(Hs, rows, M, st);
  // context share: normalised convolution over a wider time window
  // (both sums use the same weights, so their ratio is the weighted-mean share)
  const nCtx = smooth1d(N, st * CONTEXT), hCtx = smoothCols(Hs, rows, M, st * CONTEXT);
  const expected = new Float32Array(H.length);
  for (let r = 0; r < rows; r++) {
    for (let m = 0; m < M; m++) expected[r * M + m] = nCtx[m] > 0 ? (hCtx[r * M + m] / nCtx[m]) * N[m] : 0;
  }
  const E = smoothCols(smoothRows(expected, rows, M, sr), rows, M, st);
  const w = 2 * Math.PI * sr * st;          // weighted sums -> approximate window counts
  const llr = new Float32Array(H.length), ratio = new Float32Array(H.length);
  for (let i = 0; i < H.length; i++) {
    const o = O[i] * w, e = Math.max(E[i] * w, 1e-9);
    ratio[i] = o / e;
    llr[i] = o > e ? o * Math.log(o / e) - (o - e) : 0;
  }
  return { llr, ratio };
}

// Separable maximum filter on the visible part of a rows x M map.
function maxFilter(A, rows, M, t0, cols, hr, hc) {
  const tmp = new Float32Array(rows * cols), out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    let mx = -Infinity;
    for (let j = Math.max(0, t0 + c - hc); j <= Math.min(M - 1, t0 + c + hc); j++) mx = Math.max(mx, A[r * M + j]);
    tmp[r * cols + c] = mx;
  }
  for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) {
    let mx = -Infinity;
    for (let j = Math.max(0, r - hr); j <= Math.min(rows - 1, r + hr); j++) mx = Math.max(mx, tmp[j * cols + c]);
    out[r * cols + c] = mx;
  }
  return out;
}

/** 4-connected flood fill on a rows x cols grid from (r0, c0) over cells where inside(r, c). */
export function floodFill(rows, cols, r0, c0, inside, box = null) {
  const mask = new Uint8Array(rows * cols), stack = [r0 * cols + c0], cells = [];
  const [ra, rb, ca, cb] = box ?? [0, rows - 1, 0, cols - 1];
  while (stack.length) {
    const i = stack.pop();
    if (mask[i]) continue;
    const r = (i / cols) | 0, c = i % cols;
    if (r < ra || r > rb || c < ca || c > cb || !inside(r, c)) continue;
    mask[i] = 1; cells.push(i);
    if (r > 0) stack.push(i - cols);
    if (r < rows - 1) stack.push(i + cols);
    if (c > 0) stack.push(i - 1);
    if (c < cols - 1) stack.push(i + 1);
  }
  return { mask, cells, n: cells.length };
}

function bounds(mask, rows, cols) {
  let r0 = rows, r1 = -1, c0 = cols, c1 = -1;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (mask[r * cols + c]) {
    if (r < r0) r0 = r; if (r > r1) r1 = r; if (c < c0) c0 = c; if (c > c1) c1 = c;
  }
  return { r0, r1, c0, c1 };
}

/**
 * Detect spots in the visible window [t0, t1) of a rows x M count grid.
 * Returns regions { mask (rows x cols), n, llr, ratio, bounds, scale }, strongest first.
 */
export function detectSpots(H, N, rows, M, t0, t1, threshold = 0.4, max = 30) {
  const cols = t1 - t0, base = Math.max(1.5, cols / 100), rs = rows / 160;
  const scales = [[1.0 * rs, base], [1.6 * rs, 2 * base], [2.6 * rs, 4 * base]];
  const cands = [];
  for (const [sr, st] of scales) {
    const { llr, ratio } = excess(H, N, rows, M, sr, st);
    const mx = maxFilter(llr, rows, M, t0, cols, Math.ceil(2 * sr), Math.ceil(2 * st));
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const i = r * M + t0 + c, v = llr[i];
      if (v < MIN_LLR || ratio[i] < MIN_RATIO || v < mx[r * cols + c]) continue;
      const level = 1 + threshold * (ratio[i] - 1);
      const box = [r - Math.ceil(4 * sr), r + Math.ceil(4 * sr), c - Math.ceil(4 * st), c + Math.ceil(4 * st)];
      const { mask, cells, n } = floodFill(rows, cols, r, c, (rr, cc) => ratio[rr * M + t0 + cc] >= level, box);
      if (n >= 2) cands.push({ mask, cells, n, llr: v, ratio: ratio[i], scale: [sr, st], peak: [r, c] });
    }
  }
  cands.sort((a, b) => b.llr - a.llr);
  // keep the strongest; drop candidates sharing > 30% of the smaller region with a kept one
  const kept = [], owner = new Int16Array(rows * cols).fill(-1);
  for (const c of cands) {
    const shared = new Map();
    for (const i of c.cells) if (owner[i] >= 0) shared.set(owner[i], (shared.get(owner[i]) || 0) + 1);
    if ([...shared].some(([k, n]) => n / Math.min(c.n, kept[k].n) > 0.3)) continue;
    for (const i of c.cells) if (owner[i] < 0) owner[i] = kept.length;
    kept.push({ ...c, bounds: bounds(c.mask, rows, cols) });
    if (kept.length === max) break;
  }
  return kept;
}

/**
 * Smoothed brightness for the wand; compute once per frame. Single pixels differ by 0.1 or
 * more, which makes a tolerance flip between one pixel and a flood; smoothing (more along
 * time, the direction themes run in) gives a surface whose selections grow gradually.
 */
const WAND_SR = 1.5, WAND_ST = 2.5;
export function wandField(Q, rows, cols) {
  const S = smoothCols(smoothRows(Q, rows, cols, WAND_SR), rows, cols, WAND_ST);
  // smoothCols treats the outside as empty; undo that darkening at the left/right edges
  const edge = smoothCols(new Float32Array(cols).fill(1), 1, cols, WAND_ST);
  for (let i = 0; i < S.length; i++) S[i] /= edge[i % cols];
  return S;
}

/**
 * Adaptive magic wand. As in image editors it selects the connected pixels whose brightness
 * (on the smoothed field S, see wandField) is within +-t of the pixel under the pointer, but
 * it picks t itself, up to `tolerance`: the selection is grown outward in order of
 * brightness difference (a priority flood), which gives its size at every t at once. Where a
 * small step in t suddenly multiplies the size into the large regime, or the selection
 * passes MAX_FRAC of the image, it has leaked out of the structure under the pointer into
 * its surroundings, so t stops just before. Below that, it takes the most stable selection, the t where the size changes
 * least (as in MSER), so slow seepage into the surroundings is avoided too. Pointing at a
 * small structure therefore selects that structure.
 */
const STEP = 0.01, LEAK = 2.5, MIN_CELLS = 30, MIN_T = 4, MAX_FRAC = 0.02;
export function wand(S, rows, cols, r, c, tolerance) {
  const seed = S[r * cols + c];
  if (seed < 0.05) return null;               // (near) black: nothing to select
  const N = rows * cols, bucket = new Int32Array(N);
  // binary min-heap of cell ids keyed by |S - seed|
  const heap = new Int32Array(N), key = new Float32Array(N), queued = new Uint8Array(N);
  let size = 0;
  const push = (i) => {
    queued[i] = 1; key[i] = Math.abs(S[i] - seed);
    let k = size++;
    while (k > 0) { const p = (k - 1) >> 1; if (key[heap[p]] <= key[i]) break; heap[k] = heap[p]; k = p; }
    heap[k] = i;
  };
  const pop = () => {
    const top = heap[0], last = heap[--size];
    let k = 0;
    for (;;) {
      let m = 2 * k + 1;
      if (m >= size) break;
      if (m + 1 < size && key[heap[m + 1]] < key[heap[m]]) m++;
      if (key[heap[m]] >= key[last]) break;
      heap[k] = heap[m]; k = m;
    }
    heap[k] = last;
    return top;
  };
  // grow; a cell joins at the largest difference on its way in, counted in STEPs (its bucket)
  const steps = Math.max(1, Math.round(tolerance / STEP));
  const area = new Int32Array(steps + 1);      // cells with level <= k * STEP
  const order = [];
  let running = 0;
  push(r * cols + c);
  while (size) {
    const i = pop();
    running = Math.max(running, key[i]);
    if (running > tolerance) break;
    bucket[i] = Math.min(steps, Math.ceil(running / STEP - 1e-4)); order.push(i);
    area[bucket[i]]++;
    const rr = (i / cols) | 0, cc = i % cols;
    if (rr > 0 && !queued[i - cols]) push(i - cols);
    if (rr < rows - 1 && !queued[i + cols]) push(i + cols);
    if (cc > 0 && !queued[i - 1]) push(i - 1);
    if (cc < cols - 1 && !queued[i + 1]) push(i + 1);
  }
  for (let k = 1; k <= steps; k++) area[k] += area[k - 1];
  // a leak: a sudden multiplication into the large regime, or more than MAX_FRAC of the image
  const cap = Math.max(400, MAX_FRAC * N);
  let kmax = steps;
  for (let k = 1; k <= steps; k++) {
    const prev = area[k - 1], next = area[k];
    if (next > cap || (next > LEAK * prev && next > cap / 4)) { kmax = k - 1; break; }
  }
  // below that, take the most stable selection (as in MSER): where a small change of t
  // changes its size least; ties go to the larger t
  let t = kmax, best = Infinity;
  for (let k = Math.min(kmax, MIN_T); k <= kmax; k++) {
    if (area[k] < MIN_CELLS && k < kmax) continue;
    const lo = area[Math.max(0, k - 2)], hi = area[Math.min(kmax, k + 2)];
    const growth = (hi - lo) / area[k];
    if (growth <= best) { best = growth; t = k; }
  }
  const mask = new Uint8Array(N), cells = [];
  for (const i of order) if (bucket[i] <= t) { mask[i] = 1; cells.push(i); }
  if (cells.length < 3) return null;
  return { mask, cells, n: cells.length, llr: Infinity, ratio: null, user: true, bounds: bounds(mask, rows, cols),
    peak: [r, c], tolerance: t * STEP };
}

/** SVG path along the pixel edges of a mask (cells cw x ch px). Runs of edges are merged. */
export function outlinePath(mask, rows, cols, cw, ch) {
  const at = (r, c) => r >= 0 && r < rows && c >= 0 && c < cols && mask[r * cols + c] === 1;
  let d = "";
  for (let r = 0; r <= rows; r++) {           // horizontal edges between row r-1 and r
    let start = -1;
    for (let c = 0; c <= cols; c++) {
      const edge = c < cols && at(r - 1, c) !== at(r, c);
      if (edge && start < 0) start = c;
      if (!edge && start >= 0) { d += `M${(start * cw).toFixed(1)},${(r * ch).toFixed(1)}H${(c * cw).toFixed(1)}`; start = -1; }
    }
  }
  for (let c = 0; c <= cols; c++) {           // vertical edges between column c-1 and c
    let start = -1;
    for (let r = 0; r <= rows; r++) {
      const edge = r < rows && at(r, c - 1) !== at(r, c);
      if (edge && start < 0) start = r;
      if (!edge && start >= 0) { d += `M${(c * cw).toFixed(1)},${(start * ch).toFixed(1)}V${(r * ch).toFixed(1)}`; start = -1; }
    }
  }
  return d;
}

/**
 * Describe a region: the terms over-represented in its papers both against its context
 * (same rows, neighbouring years) and against the whole collection, via weighted
 * log-odds with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008).
 * `docs` = { row(i), col(i) } map papers into the visible grid (col < 0 or >= cols = outside).
 */
export function describe(region, grid, docs, terms, n = 6) {
  const { rows, cols, t0 } = grid, { mask, bounds: b } = region;
  const span = Math.max(24, 2 * (b.c1 - b.c0 + 1));
  const inside = [], context = [];
  for (let i = 0; i < docs.n; i++) {
    const r = docs.row(i), m = docs.month(i), c = m - t0;
    if (c >= 0 && c < cols && mask[r * cols + c]) inside.push(i);
    else if (r >= b.r0 && r <= b.r1 && m >= t0 + b.c0 - span && m <= t0 + b.c1 + span) context.push(i);
  }
  const V = terms.vocab.length, a = new Float32Array(V), bc = new Float32Array(V);
  const count = (list, arr) => list.forEach((i) => {
    for (let k = 0; k < terms.per; k++) { const t = terms.ids[i * terms.per + k]; if (t !== 0xffff) arr[t]++; }
  });
  count(inside, a); count(context, bc);
  const prior = terms.df, p0 = terms.dfTotal, alpha = 500 / p0;
  const z = (x, y, X, Y, j) => {
    const pj = prior[j] * alpha, P = 500;
    const la = Math.log(x + pj) - Math.log(X + P - x - pj), lb = Math.log(y + pj) - Math.log(Y + P - y - pj);
    return (la - lb) / Math.sqrt(1 / (x + pj) + 1 / (y + pj));
  };
  let A = 0, B = 0;
  for (let j = 0; j < V; j++) { A += a[j]; B += bc[j]; }
  const useContext = context.length >= 30;
  const scored = [];
  for (let j = 0; j < V; j++) {
    if (a[j] < 3) continue;
    const zg = z(a[j], terms.df[j] - a[j], A, p0 - A, j);
    const s = useContext ? Math.min(z(a[j], bc[j], A, B, j), zg) : zg;
    scored.push([s, j]);
  }
  scored.sort((x, y) => y[0] - x[0]);
  const picked = [];
  for (const [, j] of scored) {
    const t = terms.vocab[j];
    if (terms.filler.has(t) || t.split(" ").some((w) => terms.filler.has(w))) continue;
    if (picked.some((p) => p.includes(t) || t.includes(p))) continue;
    picked.push(t);
    if (picked.length === n) break;
  }
  // characteristic papers: those carrying the most of the picked terms (ties: newer first)
  const month = (i) => docs.month(i);
  const pickedIds = new Set(picked.map((t) => terms.index.get(t)));
  const best = inside.map((i) => {
    let s = 0;
    for (let k = 0; k < terms.per; k++) if (pickedIds.has(terms.ids[i * terms.per + k])) s += terms.per - k;
    return [s, i];
  }).sort((x, y) => y[0] - x[0] || month(y[1]) - month(x[1])).slice(0, 12).map(([, i]) => i);
  // months spanned by most of the region's papers (10th-90th percentile)
  const months = inside.map((i) => docs.month(i)).sort((x, y) => x - y);
  const q = (f) => months[Math.min(months.length - 1, Math.floor(f * months.length))];
  return { terms: picked, inside, nContext: context.length, papers: best, from: q(0.1), to: q(0.9) };
}

/**
 * Ellipse that stands in for a region on screen: centre and axes from the second moments
 * of its cells (in px), radii at 2 standard deviations (~ the whole region for compact
 * shapes), at least one cell plus a margin. Tilted along the main axis, so a theme that
 * drifts gets a slanted ellipse. Returns { cx, cy, rx, ry, angle (deg), d (SVG path),
 * top, bottom (extreme points), inside(x, y) }; cached per cell size.
 */
export function ellipse(region, rows, cols, cw, ch) {
  const key = `${rows}x${cols}:${cw.toFixed(3)}:${ch.toFixed(3)}`;
  if (region.ellipse?.key === key) return region.ellipse;
  const { mask, bounds: b } = region;
  let n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
  for (let r = b.r0; r <= b.r1; r++)
    for (let c = b.c0; c <= b.c1; c++)
      if (mask[r * cols + c]) {
        const x = (c + 0.5) * cw, y = (r + 0.5) * ch;
        n++; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
      }
  const cx = sx / n, cy = sy / n;
  const vxx = sxx / n - cx * cx, vyy = syy / n - cy * cy, vxy = sxy / n - cx * cy;
  // principal axes of the 2x2 covariance
  const tr = vxx + vyy, det = vxx * vyy - vxy * vxy, disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
  const l1 = tr / 2 + disc, l2 = Math.max(0, tr / 2 - disc);
  const theta = Math.abs(vxy) < 1e-9 ? (vxx >= vyy ? 0 : Math.PI / 2) : Math.atan2(l1 - vxx, vxy);
  const pad = Math.max(cw, ch, 3);
  const rx = 2 * Math.sqrt(l1) + pad, ry = Math.max(2 * Math.sqrt(l2) + pad, 4);
  const cos = Math.cos(theta), sin = Math.sin(theta);
  // extreme y points of the tilted ellipse
  const t = Math.atan2(ry * cos, rx * sin);
  const pt = (a) => ({ x: cx + rx * Math.cos(a) * cos - ry * Math.sin(a) * sin, y: cy + rx * Math.cos(a) * sin + ry * Math.sin(a) * cos });
  const [p1, p2] = [pt(t), pt(t + Math.PI)];
  const [top, bottom] = p1.y < p2.y ? [p1, p2] : [p2, p1];
  const inside = (x, y) => {
    const dx = x - cx, dy = y - cy, u = dx * cos + dy * sin, v = -dx * sin + dy * cos;
    return (u / rx) ** 2 + (v / ry) ** 2 <= 1;
  };
  const angle = (theta * 180) / Math.PI;
  const d = `M${cx - rx * cos},${cy - rx * sin} A${rx},${ry} ${angle} 1 0 ${cx + rx * cos},${cy + rx * sin}`
    + ` A${rx},${ry} ${angle} 1 0 ${cx - rx * cos},${cy - rx * sin} Z`;
  region.ellipse = { key, cx, cy, rx, ry, angle, d, top, bottom, inside };
  return region.ellipse;
}
