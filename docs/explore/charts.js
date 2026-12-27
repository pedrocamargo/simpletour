// The charts of the page, as SVG or HTML text, after those of ActivitySimViz. A mark with `data-tip` shows it as a
// tooltip.

export const SERIES = [
  ...["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
  ...["#8c564b", "#17a2c7", "#a3b000", "#939faa"],
];
export const color = (i) => SERIES[i % SERIES.length];

export const escape = (text) =>
  String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

export function format(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  if (typeof x !== "number") return String(x);
  const size = Math.abs(x);
  if (size >= 1000) return Math.round(x).toLocaleString("en");
  if (size >= 100) return x.toFixed(0);
  if (size >= 10) return String(+x.toFixed(1));
  if (size >= 0.1 || size === 0) return String(+x.toFixed(2));
  return String(+x.toPrecision(2));
}

export const percent = (x) => (x > 0 && x < 0.001 ? "<0.1%" : `${(100 * x).toFixed(x < 0.0995 ? 1 : 0)}%`);

const clip = (text, length) => (text.length > length ? `${text.slice(0, length - 1)}…` : text);

export function legend(series) {
  return `<div class="legend">${series.map((s) => `<span><i style="background:${s.color}"></i>${escape(s.name)}</span>`).join("")}</div>`;
}

// A choice tree from left to right, with the share of each alternative as a bar beside it. A branch is as thick as its
// share. A node is {name, color, share, scale?, alternatives?}.
export function choiceTree(root, width = 640) {
  const row = 24;
  const leaves = [];
  const nodes = [];
  let depth = 0;
  const place = (node, level, parent) => {
    const item = { ...node, level, parent };
    nodes.push(item);
    depth = Math.max(depth, level);
    if (node.alternatives) {
      item.items = node.alternatives.map((child) => place(child, level + 1, item));
      item.y = (item.items[0].y + item.items.at(-1).y) / 2;
    } else {
      item.y = leaves.push(item) * row;
    }
    return item;
  };
  place(root, 0, null);
  const longest = Math.max(...leaves.map((leaf) => leaf.name.length));
  const label = Math.min(190, longest * 7.4 + 16);
  width = Math.max(width, 10 + depth * 55 + label + 120); // narrower, and it scrolls
  const step = Math.min(150, (width * (width < 450 ? 0.4 : 0.55) - 30) / depth);
  const x = (item) => 10 + (item.alternatives ? item.level : depth) * step;
  const barX = 10 + depth * step + label;
  const barWidth = width - barX - 52;
  const height = leaves.length * row + 22;
  const branches = nodes
    .filter((n) => n.parent)
    .map((n) => {
      const [x0, x1] = [x(n.parent), x(n)];
      const bend = Math.min(x0 + step * 0.5, x1);
      const path = `M${x0},${n.parent.y}C${bend},${n.parent.y} ${bend - step * 0.1},${n.y} ${x0 + step * 0.72},${n.y}H${x1}`;
      return `<path d="${path}" fill="none" stroke="${n.share > 0 ? n.color : "var(--line)"}" stroke-width="${1.2 + 12 * n.share}" stroke-opacity="0.45"/>`;
    });
  const marks = nodes.map((n) => {
    if (n.alternatives) {
      if (!n.parent) return `<circle cx="${x(n)}" cy="${n.y}" r="5" class="root"/>`;
      const tip = `${n.name} nest\nShare: ${percent(n.share)}\nScale: ${format(n.scale)}`;
      return `<g data-tip="${escape(tip)}"><circle cx="${x(n)}" cy="${n.y}" r="5" fill="${n.color}"/>
        <text x="${x(n) + 7}" y="${n.y - 7}" class="nest">${escape(clip(n.name, step / 6.6))}</text>
        <text x="${x(n) + 7}" y="${n.y + 14}" class="scale">λ ${format(n.scale)}</text></g>`;
    }
    const wide = Math.max(1, barWidth * n.share);
    return `<g data-tip="${escape(`${n.name}\nShare: ${percent(n.share)}`)}">
      <rect x="${barX - label}" y="${n.y - row / 2}" width="${width - barX + label}" height="${row}" class="hit"/>
      <text x="${barX - label + 8}" y="${n.y + 4}">${escape(clip(n.name, 25))}</text>
      <rect x="${barX}" y="${n.y - 7}" width="${wide}" height="14" rx="3" fill="${n.share > 0 ? n.color : "var(--line)"}"/>
      <text x="${barX + wide + 6}" y="${n.y + 4}" class="value">${percent(n.share)}</text></g>`;
  });
  return `<svg viewBox="0 0 ${width} ${height}" class="tree-chart" style="min-width:${width}px" role="img" aria-label="Choice tree with shares">${branches.join("")}${marks.join("")}</svg>`;
}

function ticks(low, high, count = 5) {
  const rough = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= rough);
  const found = [];
  for (let t = Math.ceil(low / step) * step; t <= high + step / 1e6; t += step) found.push(Math.abs(t) < step / 1e6 ? 0 : t);
  return found;
}

// Lines named at their right end, a dashed one for `dash`. `mark` is the x of the traveller; `x` holds the position of
// each point.
export function lines({ x, series, label, mark, high, tickAt, tickText = format, valueText = format, width = 640, height = 290 }) {
  const box = { left: 46, right: width - 140, top: 12, bottom: height - 40 };
  const top = high ?? (Math.max(...series.flatMap((s) => s.values)) * 1.05 || 1);
  const px = (v) => box.left + ((v - x[0]) / (x.at(-1) - x[0])) * (box.right - box.left);
  const py = (v) => box.bottom - (Math.min(v, top) / top) * (box.bottom - box.top);
  const grid = ticks(0, top, 4).map(
    (t) => `<line x1="${box.left}" x2="${box.right}" y1="${py(t)}" y2="${py(t)}" class="grid"/><text x="${box.left - 8}" y="${py(t) + 4}" text-anchor="end">${valueText(t)}</text>`,
  );
  const axis = (tickAt ?? ticks(x[0], x.at(-1), 7)).map((t) => `<text x="${px(t)}" y="${box.bottom + 17}" text-anchor="middle">${tickText(t)}</text>`);
  const paths = series.map(
    (s) => `<path d="M${s.values.map((v, i) => `${px(x[i]).toFixed(1)},${py(v).toFixed(1)}`).join("L")}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"${s.dash ? ' stroke-dasharray="5 4"' : ""}/>`,
  );
  // The names, moved apart where the lines end together
  const names = series.map((s) => ({ ...s, y: py(s.values.at(-1)) })).sort((a, b) => a.y - b.y);
  names.forEach((n, i) => (n.y = Math.max(n.y, i ? names[i - 1].y + 15 : box.top)));
  let floor = box.bottom + 4;
  for (const n of [...names].reverse()) {
    n.y = Math.min(n.y, floor);
    floor = n.y - 15;
  }
  const ends = names.map(
    (n) => `<circle cx="${box.right + 12}" cy="${n.y}" r="4" fill="${n.color}"/><text x="${box.right + 21}" y="${n.y + 4}" class="name">${escape(clip(n.name, 19))}</text>`,
  );
  const here = mark === undefined || mark < x[0] || mark > x.at(-1) ? "" : `<line x1="${px(mark)}" x2="${px(mark)}" y1="${box.top}" y2="${box.bottom}" class="here"/>`;
  const bands = x.map((v, i) => {
    const from = i ? (px(x[i - 1]) + px(v)) / 2 : box.left;
    const to = i < x.length - 1 ? (px(v) + px(x[i + 1])) / 2 : box.right;
    const order = [...series].sort((a, b) => b.values[i] - a.values[i]);
    const tip = [`${label}: ${tickText(v)}`, ...order.map((s) => `${s.name}: ${valueText(s.values[i])}`)].join("\n");
    return `<g class="band" data-tip="${escape(tip)}"><rect x="${from}" y="${box.top}" width="${to - from}" height="${box.bottom - box.top}" class="hit"/><line x1="${px(v)}" x2="${px(v)}" y1="${box.top}" y2="${box.bottom}" class="cross"/></g>`;
  });
  return `<svg viewBox="0 0 ${width} ${height}" class="chart" role="img" aria-label="${escape(label)}">${grid.join("")}${axis.join("")}
    <line x1="${box.left}" x2="${box.right}" y1="${box.bottom}" y2="${box.bottom}" class="axis"/>${here}${paths.join("")}${ends.join("")}${bands.join("")}
    <text x="${(box.left + box.right) / 2}" y="${height - 5}" text-anchor="middle" class="title">${escape(label)}</text></svg>`;
}

// One bar of 100% for each row
export function stacked(rows, series, current) {
  const bars = rows.map((name, i) => {
    const parts = series.map((s) => {
      const share = s.values[i];
      const text = share > 0.07 ? percent(share) : "";
      return `<div style="flex:${share} 0 0;background:${s.color}" data-tip="${escape(`${name}\n${s.name}: ${percent(share)}`)}">${text}</div>`;
    });
    return `<div class="stack${i === current ? " is-current" : ""}"><span>${escape(name)}</span><div class="stack-bar">${parts.join("")}</div></div>`;
  });
  return `${legend(series)}<div class="stacks">${bars.join("")}</div>`;
}

// The share of each alternative as a bar
export function bars(names, shares) {
  const rows = names.map(
    (name, i) => `<div class="share" data-tip="${escape(`${name}\nShare: ${percent(shares[i])}`)}"><span>${escape(name)}</span><div><i style="width:${100 * shares[i]}%;background:${color(i)}"></i></div><b>${percent(shares[i])}</b></div>`,
  );
  return `<div class="shares">${rows.join("")}</div>`;
}

// Bars from a centre line, for utilities of either sign
export function effects(items) {
  const most = Math.max(...items.map((item) => Math.abs(item.value))) || 1;
  const rows = items.map((item) => {
    const size = (50 * Math.abs(item.value)) / most;
    const side = item.value < 0 ? "right:50%;background:#e55b35" : "left:50%;background:#257de0";
    return `<div class="effect${item.total ? " is-total" : ""}" data-tip="${escape(item.tip ?? item.name)}"><span>${escape(item.name)}</span><div><i style="width:${size}%;${side}"></i></div><b>${format(item.value)}</b></div>`;
  });
  return `<div class="effects">${rows.join("")}</div>`;
}

// The share of each pair of hours leaving and returning, the 24 x 24 of `values` row by row, as a square of cells
export function hourGrid(values, clock, size = 440) {
  const cell = (size - 56) / 24;
  const most = Math.max(...values);
  const cells = values.flatMap((share, i) => {
    const [out, ret] = [Math.floor(i / 24), i % 24];
    if (ret < out) return [];
    const shade = 0.04 + 0.96 * Math.sqrt(share / most);
    const tip = `Leave ${clock(out)}, return ${clock(ret)}\nShare: ${percent(share)}`;
    return `<rect x="${(48 + ret * cell).toFixed(1)}" y="${(6 + out * cell).toFixed(1)}" width="${cell.toFixed(2)}" height="${cell.toFixed(2)}" fill="rgba(37,125,224,${shade.toFixed(3)})" data-tip="${escape(tip)}"/>`;
  });
  const marks = [0, 3, 6, 9, 12, 15, 18, 21].map(
    (t) => `<text x="${48 + (t + 0.5) * cell}" y="${size - 30}" text-anchor="middle">${clock(t).slice(0, 2)}</text><text x="42" y="${10 + (t + 0.5) * cell}" text-anchor="end">${clock(t).slice(0, 2)}</text>`,
  );
  return `<svg viewBox="0 0 ${size} ${size}" class="chart grid-chart" role="img" aria-label="Share of each departure and return hour">${cells.join("")}${marks.join("")}
    <text x="${size / 2 + 20}" y="${size - 8}" text-anchor="middle" class="title">Hour of return</text>
    <text transform="translate(12 ${size / 2 - 20}) rotate(-90)" text-anchor="middle" class="title">Hour of leaving</text></svg>`;
}

// One tooltip for the page, that follows the pointer over any mark with `data-tip`
export function startTooltips() {
  const box = document.body.appendChild(Object.assign(document.createElement("div"), { className: "explore-tooltip", hidden: true }));
  document.addEventListener("pointermove", (event) => {
    const mark = event.target.closest?.("[data-tip]");
    box.hidden = !mark?.dataset.tip;
    if (box.hidden) return;
    if (box.textContent !== mark.dataset.tip) box.textContent = mark.dataset.tip;
    const x = Math.min(event.clientX + 14, innerWidth - box.offsetWidth - 8);
    const below = event.clientY + 16 + box.offsetHeight < innerHeight;
    box.style.transform = `translate(${x}px,${below ? event.clientY + 16 : event.clientY - box.offsetHeight - 10}px)`;
  });
}
