// A short plain-language summary of a set of papers, written from statistics only:
// size, period, peak, fields (arXiv categories in words), trend, and the distinctive
// topics. It is instant, works for any area, and states nothing the data does not show.

const FIELDS = {
  "cs.AI": "artificial intelligence", "cs.AR": "hardware architecture", "cs.CC": "computational complexity",
  "cs.CE": "computational science and engineering", "cs.CG": "computational geometry", "cs.CL": "natural language processing",
  "cs.CR": "security and cryptography", "cs.CV": "computer vision", "cs.CY": "computers and society", "cs.DB": "databases",
  "cs.DC": "distributed and parallel computing", "cs.DL": "digital libraries", "cs.DM": "discrete mathematics",
  "cs.DS": "algorithms and data structures", "cs.ET": "emerging technologies", "cs.FL": "formal languages and automata",
  "cs.GL": "general literature", "cs.GR": "graphics", "cs.GT": "game theory", "cs.HC": "human-computer interaction",
  "cs.IR": "information retrieval", "cs.IT": "information theory", "cs.LG": "machine learning", "cs.LO": "logic in computer science",
  "cs.MA": "multi-agent systems", "cs.MM": "multimedia", "cs.MS": "mathematical software", "cs.NA": "numerical analysis",
  "cs.NE": "neural and evolutionary computing", "cs.NI": "networking", "cs.OH": "other computer science", "cs.OS": "operating systems",
  "cs.PF": "performance", "cs.PL": "programming languages", "cs.RO": "robotics", "cs.SC": "symbolic computation", "cs.SD": "sound and audio",
  "cs.SE": "software engineering", "cs.SI": "social and information networks", "cs.SY": "systems and control",
};
export const fieldName = (c) => FIELDS[c] ?? c;

const list = (xs) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs.at(-1)}`);
const pct = (x) => `${Math.round(x * 100)}%`;

function period(m, startYear) {
  const y = startYear + Math.floor(m / 12), q = (m % 12) / 12;
  return `${q < 1 / 3 ? "early" : q < 2 / 3 ? "mid" : "late"} ${y}`;
}

/**
 * papers:     indices of the papers in the area
 * month(i), category(i): accessors; monthTotal[m]: papers in the whole sample per month
 * terms:      distinctive terms (most distinctive first)
 * opts:       { startYear, ratio (spots only), from, to (10th/90th percentile months) }
 * Returns an HTML string (terms and names are escaped by the caller's data: plain words only).
 */
export function summarize(papers, month, category, monthTotal, terms, opts) {
  const n = papers.length, { startYear, from, to, ratio } = opts;
  const y0 = startYear + Math.floor(from / 12), y1 = startYear + Math.floor(to / 12);
  const parts = [];

  // size and period, with a peak if the area spans several years
  let when = y0 === y1 ? `in ${y0}` : `mostly from ${y0}–${y1}`;
  const share = new Map();                       // share of each month's papers in the area
  papers.forEach((i) => share.set(month(i), (share.get(month(i)) || 0) + 1));
  if (y1 - y0 >= 2) {
    let best = -1, peak = from;
    for (let m = from; m <= to; m++) {
      let s = 0;
      for (let d = -2; d <= 2; d++) s += (share.get(m + d) || 0) / Math.max(1, monthTotal[m + d] || 0);
      if (s > best) { best = s; peak = m; }
    }
    when += `, peaking in ${period(peak, startYear)}`;
  }
  parts.push(`<b>${n.toLocaleString("en-US")} papers</b> ${when}.`);

  // fields
  const cats = new Map();
  papers.forEach((i) => cats.set(category(i), (cats.get(category(i)) || 0) + 1));
  const top = [...cats].sort((a, b) => b[1] - a[1]).map(([c, k]) => [fieldName(c), k / n]);
  if (top[0][1] >= 0.75) parts.push(`Almost all are ${top[0][0]}.`);
  else if (top[0][1] >= 0.4) parts.push(`Mostly ${top[0][0]} (${pct(top[0][1])})${top[1] ? `, with ${top[1][0]} (${pct(top[1][1])})` : ""}.`);
  else parts.push(`A mix of ${list(top.slice(0, 3).map(([f, s]) => `${f} (${pct(s)})`))}.`);

  // topics
  if (terms.length) parts.push(`Distinctive topics: ${list(terms.slice(0, 4).map((t) => `<em>${t}</em>`))}.`);

  // dynamics: spots report their excess; other areas their trend within the period
  if (ratio) {
    parts.push(`That is ${ratio.toFixed(1)}× the usual density of this theme in the surrounding years.`);
  } else if (y1 - y0 >= 2) {
    const mid = (from + to) / 2;
    let a = 0, b = 0, na = 0, nb = 0;
    for (let m = from; m <= to; m++) {
      const s = (share.get(m) || 0), t = monthTotal[m] || 0;
      if (m < mid) { a += s; na += t; } else { b += s; nb += t; }
    }
    const g = (b / Math.max(1, nb)) / Math.max(1e-9, a / Math.max(1, na));
    if (g > 1.3) parts.push(`Its share of arXiv grew ${g.toFixed(1)}× over the period.`);
    else if (g < 0.77) parts.push(`Its share of arXiv shrank to ${pct(g)} of its earlier level.`);
    else parts.push("Its share of arXiv stayed roughly steady.");
  }
  return parts.join(" ");
}
