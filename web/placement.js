// Boundary labelling: region labels sit in gutters above and below the image, so they
// never cover data. Each region gets an anchor on its outline: the middle of its
// topmost (or bottommost) pixel run. Its leader runs straight up (or down) from there
// out of the image, then bends to the label.
//
// Within a gutter the labels keep the left-to-right order of their anchors, which
// keeps the bent parts of the leaders from crossing. Each region goes to the gutter whose
// straight leader is cheaper: crossing other regions costs, and so does length. Labels are
// admitted in priority order while their gutter still has room, then laid out by
// pushing right and pulling left from their ideal positions.

const GAP = 10;

function layoutRow(items, width) {
  items.sort((a, b) => a.anchorX - b.anchorX);
  let x = -Infinity;
  for (const it of items) { it.x = Math.max(it.anchorX - it.w / 2, x); x = it.x + it.w + GAP; }      // push right
  let right = width;
  for (let i = items.length - 1; i >= 0; i--) { items[i].x = Math.min(items[i].x, right - items[i].w); right = items[i].x - GAP; } // pull left
  let left = 0;
  for (const it of items) { it.x = Math.max(it.x, left); left = it.x + it.w + GAP; }                  // re-clamp left edge
  return items;
}

const fits = (items, width) => items.reduce((s, it) => s + it.w, 0) + GAP * Math.max(0, items.length - 1) <= width;

/**
 * items: [{ id, priority, w, height, bottomDist, top: {x, y, crossings}, bottom: {x, y, crossings} }]
 *        anchors in image px; crossings = other regions the straight leader would pass through
 * width: gutter width in px; maxPerSide: hard cap on labels per gutter
 * Returns { top: [...], bottom: [...] }, each item with side, anchorX, anchorY and label x.
 */
export function layoutGutters(items, width, maxPerSide = 6) {
  const sides = { top: [], bottom: [] };
  for (const it of [...items].sort((a, b) => b.priority - a.priority)) {
    // a crossed region costs as much as half the image height of extra leader
    const cost = (side) => it[side].crossings + (2 * (side === "top" ? it.top.y : it.bottomDist)) / it.height;
    const pref = cost("top") <= cost("bottom") ? "top" : "bottom";
    for (const side of [pref, pref === "top" ? "bottom" : "top"]) {
      const next = [...sides[side], { ...it, side, anchorX: it[side].x, anchorY: it[side].y }];
      if (next.length <= maxPerSide && fits(next, width)) { sides[side] = next; break; }
    }
  }
  return { top: layoutRow(sides.top, width), bottom: layoutRow(sides.bottom, width) };
}
