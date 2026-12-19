// Timepixel: temporal-thematic pixel diagram (after Knabben et al., VMV 2021) with dense embeddings.
// x = month, y = position on a 1D self-organising map of the documents' sentence embeddings.
// The collection (arXiv, Old Bailey, ...) is picked by ?d=<name>; all wording comes from its meta.json.
// Spots (unusually dense areas) are labelled above and below the image, theme bands on the
// right; pointing at the image selects the area under the pointer like a magic wand.

import { layoutGutters } from "./placement.js";
import { detectSpots, wand, wandField, ellipse, outlinePath, describe } from "./regions.js";
import { summarize } from "./summary.js";

const GUTTER = 52, AXIS = 22;                       // px for spot labels above/below, year axis
const ROWS = 224, GAMMA = 3, SMOOTH = 1;
const THRESHOLD = 0.4, TOLERANCE = 0.12, MAX_SPOTS = 16;
// single-hue scale, dark to light, so the amber annotations stand out
const STOPS = [[0, 6, 8, 14], [0.25, 21, 37, 66], [0.5, 37, 86, 128], [0.75, 92, 156, 186], [1, 226, 241, 246]];
const $ = (s) => document.querySelector(s);
const svgNS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, text) => {
  const e = tag.startsWith("svg:") ? document.createElementNS(svgNS, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
};
const fmt = (x) => x.toLocaleString("en-US");

let meta, month, cat, pos, themes, terms, titles, frame, monthCount;
const DATASET = globalThis.TIMEPIXEL_DATASET ?? new URLSearchParams(location.search).get("d") ?? "arxiv";
const unit = (k) => meta.page.unit[k === 1 ? 0 : 1];
const state = { hover: null, band: null, spots: [], kept: [], pinned: null };

// ---------------------------------------------------------------- data

// Embedded build: window.TIMEPIXEL_DATA holds gzip+base64 files (works from file://);
// otherwise the files are fetched from ./data/<dataset> (needs a web server).
async function asset(name, json = false) {
  let buf;
  const packed = globalThis.TIMEPIXEL_DATA?.[name];
  if (packed) {
    const bytes = Uint8Array.from(atob(packed), (c) => c.charCodeAt(0));
    buf = await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  } else {
    if (!/^[a-z0-9_-]+$/.test(DATASET)) throw new Error(`unknown collection ${DATASET}`);
    const res = await fetch(`data/${DATASET}/${name}`);
    if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
    buf = await res.arrayBuffer();
  }
  return json ? JSON.parse(new TextDecoder().decode(buf)) : buf;
}

async function load() {
  meta = await asset("meta.json", true);
  const [docs, th, ids, vocab, tt] = await Promise.all([asset("docs.bin"), asset("themes.json", true),
    asset("terms.bin"), asset("terms.json", true), asset("titles.json", true)]);
  const n = meta.n;
  month = new Uint16Array(docs, 0, n);
  cat = new Uint8Array(docs, 2 * n, n);
  pos = new Uint16Array(docs, 3 * n + (n % 2), n);
  themes = th;
  titles = tt;
  terms = { ids: new Uint16Array(ids), vocab, per: meta.termsPerDoc, filler: new Set(meta.page.filler),
    index: new Map(vocab.map((t, i) => [t, i])), df: new Float32Array(vocab.length), dfTotal: 0 };
  for (const t of terms.ids) if (t !== 0xffff) { terms.df[t]++; terms.dfTotal++; }
  monthCount = new Float64Array(meta.months);
  for (let i = 0; i < n; i++) monthCount[month[i]]++;
}

// ---------------------------------------------------------------- image

function lut() {
  const out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < STOPS.length - 2 && t > STOPS[k + 1][0]) k++;
    const [a, b] = [STOPS[k], STOPS[k + 1]], f = (t - a[0]) / (b[0] - a[0]);
    for (let c = 0; c < 3; c++) out[i * 3 + c] = Math.round(a[c + 1] + f * (b[c + 1] - a[c + 1]));
  }
  return out;
}

// Each column pools the months m-w..m+w with the smallest w that holds minDocs documents.
function windows() {
  const M = meta.months, cum = new Float64Array(M + 1), MIN_DOCS = meta.page.minDocs ?? 1200;
  for (let m = 0; m < M; m++) cum[m + 1] = cum[m] + monthCount[m];
  return Array.from({ length: M }, (_, m) => {
    let w = 0;
    while (w < 36 && cum[Math.min(M, m + w + 1)] - cum[Math.max(0, m - w)] < MIN_DOCS) w++;
    const a = Math.max(0, m - w), b = Math.min(M, m + w + 1);
    return { a, b, n: cum[b] - cum[a] };
  });
}

// Share of each period's documents per (row, column), smoothed vertically, rank-normalised per
// column (paper Sec. 3.4) with a contrast exponent.
function computeFrame() {
  const rows = ROWS, cols = meta.months, raw = new Float32Array(rows * cols), wins = windows();
  for (let i = 0; i < meta.n; i++) raw[((pos[i] * rows) / 65536 | 0) * cols + month[i]]++;
  const M = new Float32Array(rows * cols), cum = new Float64Array(cols + 1);
  for (let r = 0; r < rows; r++) {
    for (let m = 0; m < cols; m++) cum[m + 1] = cum[m] + raw[r * cols + m];
    for (let c = 0; c < cols; c++) { const { a, b, n } = wins[c]; M[r * cols + c] = n > 0 ? (cum[b] - cum[a]) / n : 0; }
  }
  const R = Math.ceil(SMOOTH * 3), k = [];
  for (let j = -R; j <= R; j++) k.push(Math.exp(-(j * j) / (2 * SMOOTH * SMOOTH)));
  const B = new Float32Array(M.length);
  for (let c = 0; c < cols; c++) for (let i = 0; i < rows; i++) {
    let s = 0, w = 0;
    for (let j = Math.max(-R, -i); j <= Math.min(R, rows - 1 - i); j++) { s += M[(i + j) * cols + c] * k[j + R]; w += k[j + R]; }
    B[i * cols + c] = s / w;
  }
  const Q = new Float32Array(B.length), col = new Float32Array(rows), idx = new Uint16Array(rows);
  for (let c = 0; c < cols; c++) {
    let nz = 0;
    for (let r = 0; r < rows; r++) { const v = B[r * cols + c]; if (v > 1e-9) { col[nz] = v; idx[nz++] = r; } }
    const order = Array.from({ length: nz }, (_, i) => i).sort((a, b) => col[a] - col[b]);
    for (let s = 0; s < nz;) {
      let e = s;
      while (e + 1 < nz && col[order[e + 1]] === col[order[s]]) e++;
      const q = (((s + e) / 2 + 1) / nz) ** GAMMA;
      for (let t = s; t <= e; t++) Q[idx[order[t]] * cols + c] = q;
      s = e + 1;
    }
  }
  const L = lut(), img = new ImageData(cols, rows);
  for (let i = 0; i < Q.length; i++) {
    const li = Math.round(Q[i] * 255) * 3;
    img.data.set([L[li], L[li + 1], L[li + 2], 255], i * 4);
  }
  return { rows, cols, raw, Q, img, S: wandField(Q, rows, cols) };
}

// ---------------------------------------------------------------- regions

const grid = () => ({ rows: frame.rows, cols: frame.cols, t0: 0 });
const docs = () => ({ n: meta.n, row: (i) => (pos[i] * frame.rows) / 65536 | 0, month: (i) => month[i] });
const info = (r) => (r.info ??= describe(r, grid(), docs(), terms));
const yearOf = (m) => meta.start.year + Math.floor(m / 12);
const years = (a, b) => (yearOf(a) === yearOf(b) ? `${yearOf(a)}` : `${yearOf(a)}–${yearOf(b)}`);

function regionTitle(r) {
  const t = info(r).terms;
  let out = t[0] ?? "(no distinctive terms)";
  for (const x of t.slice(1, 3)) if ((out + " · " + x).length <= 30) out += " · " + x;
  return out;
}
const regionMeta = (r) => {
  const d = info(r);
  return r.user ? `${years(d.from, d.to)} · ${fmt(d.inside.length)} ${unit(d.inside.length)}` : `${years(d.from, d.to)} · ${r.ratio.toFixed(1)}× usual density`;
};

// a theme band as a region over all months, so it is described like any other area
function bandRegion(t) {
  if (t.region) return t.region;
  const { rows, cols } = frame, r0 = Math.round(t.p0 * rows), r1 = Math.max(r0, Math.round(t.p1 * rows) - 1);
  const mask = new Uint8Array(rows * cols).fill(1, r0 * cols, (r1 + 1) * cols);
  return (t.region = { mask, n: (r1 - r0 + 1) * cols, user: false, ratio: null, band: t, bounds: { r0, r1, c0: 0, c1: cols - 1 } });
}

// ---------------------------------------------------------------- layout

function box() {
  const c = $("#image").getBoundingClientRect();
  return { w: c.width, h: c.height, left: c.left, top: c.top };
}

function render() {
  drawOverlay();
  drawSpots();
  drawThemes();
}

// year axis, the live wand outline and the highlighted theme band
function drawOverlay() {
  const svg = $("#overlay"), { w, h } = box();
  svg.replaceChildren();
  // labels at least ~50 px apart, on round years; a tick per year while those stay 3 px apart
  const perYear = (12 / meta.months) * w;
  const every = [1, 2, 5, 10, 20, 25, 50, 100].find((s) => s * perYear >= 50) ?? 100;
  const tick = perYear >= 3 ? 1 : every;
  const axis = el("svg:g", { class: "axis" });
  for (let m = 0; m < meta.months; m += 12) {
    const x = (m / meta.months) * w, y = yearOf(m);
    if (y % tick === 0) axis.append(el("svg:line", { x1: x, x2: x, y1: h, y2: h + 4 }));
    if (y % every === 0) axis.append(el("svg:text", { x, y: h + 16, "text-anchor": "middle" }, y));
  }
  svg.append(axis);
  if (state.band) {
    const y0 = state.band.p0 * h, y1 = state.band.p1 * h;
    svg.append(el("svg:path", { class: "band-shade", d: `M0,0 H${w} V${y0} H0 Z M0,${y1} H${w} V${h} H0 Z` }));
  }
  if (state.hover && !state.kept.includes(state.hover)) {
    const d = outlinePath(state.hover.mask, frame.rows, frame.cols, w / frame.cols, h / frame.rows);
    const clip = el("svg:clipPath", { id: "overlay-clip" });
    clip.append(el("svg:rect", { width: w, height: h }));
    const g = el("svg:g", { "clip-path": "url(#overlay-clip)" });
    g.append(el("svg:path", { class: "casing", d }), el("svg:path", { class: "outline live", d }));
    svg.append(clip, g);
  }
}

// spots and kept areas: ellipses, with labels in the gutters above and below the image
function drawSpots() {
  const svg = $("#spots");
  svg.replaceChildren();
  const all = [...state.kept, ...state.spots];
  if (!all.length) return;
  const { w, h } = box(), top = $("#image").offsetTop;
  const cw = w / frame.cols, ch = h / frame.rows;
  const mono = getComputedStyle(document.body).getPropertyValue("--mono");
  const ctx = (drawSpots.ctx ??= document.createElement("canvas").getContext("2d"));
  const width = (text, font) => { ctx.font = font; return ctx.measureText(text).width; };
  // drop a spot whose ellipse is largely covered by a stronger (earlier) one's
  const shown = [];
  for (const r of [...state.kept, ...state.spots]) {
    if (shown.length >= state.kept.length + MAX_SPOTS) break;
    const e = ellipse(r, frame.rows, frame.cols, cw, ch);
    const covered = shown.some((o) => {
      const f = ellipse(o, frame.rows, frame.cols, cw, ch);
      let hit = 0, tot = 0;
      for (let u = -0.9; u <= 0.9; u += 0.2) for (let v = -0.9; v <= 0.9; v += 0.2) {
        if (u * u + v * v > 1) continue;
        const rad = (e.angle * Math.PI) / 180, px = e.rx * u, py = e.ry * v;
        tot++; if (f.inside(e.cx + px * Math.cos(rad) - py * Math.sin(rad), e.cy + px * Math.sin(rad) + py * Math.cos(rad))) hit++;
      }
      return hit / tot > 0.12 && !r.user;
    });
    if (!covered) shown.push(r);
  }
  const items = shown.map((r) => {
    const e = ellipse(r, frame.rows, frame.cols, cw, ch);
    const crossings = (x, from, to) => all.filter((o) => o !== r && (() => {
      const f = ellipse(o, frame.rows, frame.cols, cw, ch);
      for (let y = from; y < to; y += 2) if (f.inside(x, y)) return true;
      return false;
    })()).length;
    const tw = Math.max(width(regionTitle(r), `600 12px ${mono}`), width(regionMeta(r), `11px ${mono}`));
    return { id: r, priority: r.user ? 1e9 : r.llr, w: Math.ceil(tw) + 18, height: h,
      top: { x: e.top.x, y: Math.max(0, e.top.y), crossings: crossings(e.top.x, 0, e.top.y - 1) },
      bottom: { x: e.bottom.x, y: Math.min(h, e.bottom.y), crossings: crossings(e.bottom.x, e.bottom.y + 1, h) },
      bottomDist: h - Math.min(h, e.bottom.y) };
  });
  const placed = layoutGutters(items, w, Math.max(2, Math.floor(w / 150)));
  const clip = el("svg:clipPath", { id: "image-clip" });
  clip.append(el("svg:rect", { x: 0, y: top, width: w, height: h }));
  const shapes = el("svg:g", { "clip-path": "url(#image-clip)" }), leaders = el("svg:g"), labels = el("svg:g");
  svg.append(clip, shapes, leaders, labels);
  for (const p of [...placed.top, ...placed.bottom]) {
    const r = p.id, up = p.side === "top", tf = `translate(0,${top})`;
    const d = ellipse(r, frame.rows, frame.cols, cw, ch).d;
    const shape = el("svg:path", { class: "outline", d, transform: tf });
    shapes.append(el("svg:path", { class: "casing", d, transform: tf }), shape);
    const by = up ? 4 : top + h + AXIS + GUTTER - 40, edge = up ? top : top + h + AXIS;
    const ld = `M${p.anchorX},${top + p.anchorY} V${edge} L${p.x + p.w / 2},${up ? by + 36 : by}`;
    leaders.append(el("svg:path", { class: "casing", d: ld }), el("svg:path", { class: "leader", d: ld }),
      el("svg:circle", { class: "dot", cx: p.anchorX, cy: top + p.anchorY, r: 2.5 }));
    const g = el("svg:g", { class: `label${r.user ? " user" : ""}`, tabindex: 0 });
    g.append(el("svg:rect", { x: p.x, y: by, width: p.w, height: 36, rx: 3 }),
      el("svg:text", { class: "title", x: p.x + 9, y: by + 15 }, regionTitle(r)),
      el("svg:text", { class: "meta", x: p.x + 9, y: by + 29 }, regionMeta(r)));
    const at = () => g.getBoundingClientRect();
    const on = (v) => { shape.classList.toggle("active", v); g.classList.toggle("active", v); if (!state.pinned) showCard(v ? r : null, at()); };
    g.addEventListener("pointerenter", () => on(true));
    g.addEventListener("pointerleave", () => on(false));
    g.addEventListener("focus", () => on(true));
    g.addEventListener("blur", () => on(false));
    g.addEventListener("pointerdown", (e) => e.stopPropagation());
    g.addEventListener("click", (e) => { e.stopPropagation(); pin(r, at()); });
    labels.append(g);
  }
}

// theme bands: a ribbon from each band's extent at the image edge to its label
function drawThemes() {
  const side = $("#themes");
  side.replaceChildren();
  const narrow = matchMedia("(max-width: 760px)").matches;
  const { h } = box(), W = side.clientWidth, n = themes.length, gap = 3, BX = 26;
  // the cards end where the caption below them begins, however long it is
  const below = side.parentElement.getBoundingClientRect().bottom - $("#image").getBoundingClientRect().bottom;
  const H = narrow ? h : Math.min(h, h - ($("#caption").offsetHeight + 4 - below));
  const bh = Math.min(66, Math.floor(H / n) - gap);
  const lines = narrow ? 3 : Math.max(1, Math.floor((bh - 8 - 15) / 13.2));
  const top = themes.map((t) => ((t.p0 + t.p1) / 2) * h - bh / 2);
  for (let i = 0; i < n; i++) top[i] = Math.max(top[i], i ? top[i - 1] + bh + gap : 0);
  for (let i = n - 1; i >= 0; i--) top[i] = Math.min(top[i], (i === n - 1 ? H : top[i + 1] - gap) - bh);
  const svg = el("svg:svg", { class: "ribbons", width: W, height: h });
  if (!narrow) side.append(svg);
  themes.forEach((t, i) => {
    const y0 = t.p0 * h + 0.75, y1 = t.p1 * h - 0.75, b0 = top[i], b1 = top[i] + bh, k = BX / 2;
    const g = el("svg:g", { class: `ribbon${i % 2 ? " odd" : ""}` });
    g.append(el("svg:path", { d: `M0,${y0} C${k},${y0} ${k},${b0} ${BX},${b0} V${b1} C${k},${b1} ${k},${y1} 0,${y1} Z` }),
      el("svg:rect", { class: "edge", x: 0, y: y0, width: 3, height: Math.max(1, y1 - y0) }));
    svg.append(g);
    const card = el("div", { class: `theme${i % 2 ? " odd" : ""}`, tabindex: 0 });
    if (!narrow) Object.assign(card.style, { position: "absolute", top: `${top[i]}px`, height: `${bh}px`, left: `${BX}px`, right: "0" });
    card.style.setProperty("--lines", lines);
    const head = el("div", { class: "head" });
    head.append(el("b", {}, t.title), sparkline(t.share));
    card.append(head, el("p", {}, t.sentence || `Distinctive terms: ${t.terms.join(", ")}.`));
    const at = () => { const b = card.getBoundingClientRect(); return { left: b.left, right: b.right, top: b.top, bottom: b.bottom, preferLeft: true }; };
    const on = (v) => {
      state.band = v ? t : null;
      g.classList.toggle("active", v); card.classList.toggle("active", v);
      drawOverlay();
      if (!state.pinned) showCard(v ? bandRegion(t) : null, at());
    };
    card.addEventListener("pointerenter", () => on(true));
    card.addEventListener("pointerleave", () => on(false));
    card.addEventListener("focus", () => on(true));
    card.addEventListener("blur", () => on(false));
    card.addEventListener("click", (e) => { e.stopPropagation(); pin(bandRegion(t), at()); });
    side.append(card);
  });
}

function sparkline(share, w = 44, h = 12) {
  const max = Math.max(...share), n = share.length;
  const pts = share.map((v, i) => `${((i / (n - 1)) * w).toFixed(1)},${(h - (v / max) * (h - 1)).toFixed(1)}`);
  const svg = el("svg:svg", { class: "spark", width: w, height: h, "aria-hidden": "true" });
  svg.append(el("svg:path", { class: "area", d: `M0,${h} L${pts.join(" L")} L${w},${h} Z` }),
    el("svg:path", { class: "line", d: `M${pts.join(" L")}` }));
  return svg;
}

// ---------------------------------------------------------------- card (summary + documents)

function showCard(r, at) {
  const card = $("#card");
  if (!r) { card.hidden = true; return; }
  const d = info(r);
  card.replaceChildren();
  const kind = r.band ? "theme" : state.kept.includes(r) ? "your selection" : r.user ? "under the pointer" : "spot";
  card.append(el("p", { class: "kind" }, kind));
  if (r.band) card.append(el("h2", {}, r.band.title), el("p", { class: "sentence" }, r.band.sentence));
  else if (!r.user) card.append(el("h2", {}, regionTitle(r)));
  const text = el("p", { class: "summary" });
  text.innerHTML = summarize(d.inside, (i) => month[i], (i) => meta.categories[cat[i]], monthCount, d.terms,
    { startYear: meta.start.year, from: d.from, to: d.to, ratio: r.user || r.band ? null : r.ratio,
      names: meta.categoryNames, unit: meta.page.unit, shareOf: meta.page.shareOf });
  const ol = el("ol");
  for (const i of d.papers.slice(0, 5)) {
    const li = el("li");
    li.append(el("time", {}, `${yearOf(month[i])}`), el("a", { href: meta.page.link.replace("{id}", encodeURIComponent(titles.ids[i])), target: "_blank", rel: "noopener" }, titles.titles[i]));
    ol.append(li);
  }
  card.append(text, ol, el("p", { class: "hint" }, state.pinned === r ? "Esc or click outside to close" : r.band || !r.user ? "Click to keep this card open" : "Click to keep this area"));
  card.hidden = false;
  card.classList.toggle("pinned", state.pinned === r);
  // beside the anchor rectangle, on the side with room, never covering it
  const cw = card.offsetWidth, chh = card.offsetHeight, W = innerWidth, H = innerHeight, m = 8, g = 12;
  const a = at;
  let x, y;
  if (a.right + g + cw <= W - m && !a.preferLeft) { x = a.right + g; y = a.top; }
  else if (a.left - g - cw >= m) { x = a.left - g - cw; y = a.top; }
  else if (a.right + g + cw <= W - m) { x = a.right + g; y = a.top; }
  else {
    x = Math.min(Math.max(m, a.left), W - m - cw);
    y = a.bottom + g + chh <= H - m ? a.bottom + g : a.top - g - chh;
  }
  y = Math.min(Math.max(m, y), H - m - chh);
  Object.assign(card.style, { left: `${x}px`, top: `${y}px` });
}

function pin(r, at) {
  state.pinned = r;
  showCard(r, at);
}

function unpin() {
  state.pinned = null;
  showCard(null);
}

// screen rectangle of a region's cells
function regionRect(r) {
  const { w, h, left, top } = box(), b = r.bounds, cw = w / frame.cols, ch = h / frame.rows;
  return { left: left + b.c0 * cw, right: left + (b.c1 + 1) * cw, top: top + b.r0 * ch, bottom: top + (b.r1 + 1) * ch };
}

// ---------------------------------------------------------------- pointer on the image

function setupPointer() {
  const plot = $("#image").parentElement;
  let pending = null, lastCell = -1;
  const cellAt = (e) => {
    const { w, h, left, top } = box(), x = e.clientX - left, y = e.clientY - top;
    if (x < 0 || y < 0 || x >= w || y >= h) return null;
    return [Math.floor((y / h) * frame.rows), Math.floor((x / w) * frame.cols)];
  };
  const regionAt = ([r, c]) => state.kept.find((k) => k.mask[r * frame.cols + c])
    ?? wand(frame.S, frame.rows, frame.cols, r, c, TOLERANCE);
  plot.addEventListener("pointermove", (e) => {
    if (state.pinned) return;
    pending = e;
    requestAnimationFrame(() => {
      if (!pending) return;
      const ev = pending, cell = cellAt(ev);
      pending = null;
      if (!cell) { if (state.hover) { state.hover = null; lastCell = -1; drawOverlay(); showCard(null); } return; }
      const id = cell[0] * frame.cols + cell[1];
      if (id !== lastCell) { lastCell = id; state.hover = regionAt(cell); drawOverlay(); }
      if (state.hover) showCard(state.hover, regionRect(state.hover)); else showCard(null);
    });
  });
  plot.addEventListener("pointerleave", () => {
    pending = null; lastCell = -1;
    if (!state.pinned) { state.hover = null; drawOverlay(); showCard(null); }
  });
  plot.addEventListener("click", (e) => {
    e.stopPropagation();
    const cell = cellAt(e);
    if (state.pinned) { unpin(); if (!cell) return; }
    if (!cell) return;
    const r = regionAt(cell);
    if (!r) { state.kept = []; render(); return; }
    if (!state.kept.includes(r)) state.kept = e.shiftKey ? [...state.kept, r] : [r];
    state.hover = null;
    render();
    pin(r, regionRect(r));
  });
  document.addEventListener("click", (e) => { if (state.pinned && !$("#card").contains(e.target)) unpin(); });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    unpin(); state.kept = []; state.hover = null; render();
  });
}

// ---------------------------------------------------------------- boot

function canvasLabel() {
  $("#image").setAttribute("aria-label", `Pixel diagram: ${meta.page.what} by month (x) and theme (y)`);
}

(async function main() {
  try {
    await load();
  } catch (err) {
    $("#loading").textContent = `Could not load the data (${err.message}).`;
    return;
  }
  document.title = meta.page.title;
  canvasLabel();
  frame = computeFrame();
  const canvas = $("#image");
  canvas.width = frame.cols; canvas.height = frame.rows;
  canvas.getContext("2d").putImageData(frame.img, 0, 0);
  state.spots = detectSpots(frame.raw, monthCount, frame.rows, meta.months, 0, meta.months, THRESHOLD);
  $("#caption").innerHTML = `<b>${fmt(meta.n)}</b> ${meta.page.what}, ${meta.start.year}–${yearOf(meta.months - 1)}.
    Left to right: time; top to bottom: meaning (a self-organising map of sentence embeddings);
    brightness: how crowded a theme is for its time. After Knabben et al., VMV 2021. ${meta.page.source}`;
  $("#loading").remove();
  setupPointer();
  render();
  new ResizeObserver(render).observe($("#stage"));
})();
