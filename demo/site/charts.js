// Small SVG charts. Each one is drawn for the current width of its container,
// so text keeps its size on a phone. All text is set with textContent.

const SVG = "http://www.w3.org/2000/svg";

export function el(tag, attributes = {}, ...children) {
  const svgTags = ["svg", "g", "line", "circle", "rect", "path", "text"];
  const node = svgTags.includes(tag) ? document.createElementNS(SVG, tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

const tooltip = document.getElementById("tooltip");

function place(x, y) {
  const box = tooltip.getBoundingClientRect();
  tooltip.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - box.width - 8))}px`;
  tooltip.style.top = `${y + box.height + 26 > innerHeight ? y - box.height - 12 : y + 16}px`;
}

/** Show a value and its label on hover, touch and keyboard focus. */
export function describe(node, value, label) {
  node.setAttribute("tabindex", "0");
  node.setAttribute("aria-label", `${label}: ${value}`);
  if (node instanceof SVGElement) node.setAttribute("role", "img");
  const show = (x, y) => {
    tooltip.replaceChildren(el("strong", {}, value), label);
    tooltip.hidden = false;
    place(x, y);
  };
  node.addEventListener("pointermove", (e) => show(e.clientX, e.clientY));
  node.addEventListener("focus", () => {
    const box = node.getBoundingClientRect();
    show(box.left + box.width / 2, box.top + box.height / 2);
  });
  for (const event of ["pointerleave", "blur"]) node.addEventListener(event, () => (tooltip.hidden = true));
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") tooltip.hidden = true;
});

const drawn = new Map();
new ResizeObserver(() => {
  for (const [box, chart] of drawn) if (box.clientWidth !== chart.width) redraw(box);
}).observe(document.body);

function redraw(box) {
  const chart = drawn.get(box);
  chart.width = box.clientWidth;
  box.replaceChildren(chart.draw(Math.max(chart.width, 260)));
}

function mount(box, draw) {
  drawn.set(box, { draw, width: 0 });
  redraw(box);
}

const canvas = (width, height, label) =>
  el("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "group", "aria-label": label });
const line = (x1, y1, x2, y2, className) => el("line", { x1, y1, x2, y2, class: className });
const text = (x, y, content, className = "", anchor = "start") =>
  el("text", { x, y, class: className, "text-anchor": anchor }, content);

function dot(svg, x, y, className, value, label) {
  svg.append(el("circle", { cx: x, cy: y, r: 6, class: className }));
  const hit = el("circle", { cx: x, cy: y, r: 13, class: "hit" });
  describe(hit, value, label);
  svg.append(hit);
}

/** One row per item, dots on a shared scale, optional range lines behind them. */
export function dotRows(box, { rows, ticks, position, format, label }) {
  mount(box, (width) => {
    const rowHeight = 74;
    const left = 10;
    const right = width - 16;
    const height = rows.length * rowHeight + 26;
    const svg = canvas(width, height, label);
    const x = (v) => left + position(v) * (right - left);
    for (const tick of ticks) {
      svg.append(line(x(tick), 0, x(tick), height - 24, "grid"));
      svg.append(text(x(tick), height - 6, format(tick), "", tick === ticks[0] ? "start" : tick === ticks.at(-1) ? "end" : "middle"));
    }
    rows.forEach((row, r) => {
      const top = r * rowHeight;
      svg.append(text(0, top + 18, row.name, "name"));
      if (width > 560) svg.append(text(width, top + 18, row.note, "", "end"));
      row.points.forEach((point, p) => {
        const y = top + (row.points.length > 1 && point.low !== undefined ? 36 + p * 17 : 44);
        if (point.low !== undefined) {
          svg.append(el("line", {
            x1: x(point.low), x2: x(point.high), y1: y, y2: y, class: `stroke-${point.series}`, "stroke-width": 2,
          }));
        }
        const mark = point.hollow ? "hollow" : `fill-${point.series} ring`;
        dot(svg, x(point.value), y, mark, point.text, `${row.name}, ${point.label}`);
      });
    });
    return svg;
  });
}

/** Lines over ordered categories, each point with its own tooltip. */
export function lines(box, { categories, series, ticks, label }) {
  mount(box, (width) => {
    const height = 320;
    const [left, right, top, bottom] = [36, width - 24, 12, height - 46];
    const svg = canvas(width, height, label);
    const x = (i) => left + 20 + (i * (right - left - 20)) / (categories.length - 1);
    const y = (v) => bottom - (v / ticks.at(-1)) * (bottom - top);
    for (const tick of ticks) {
      svg.append(line(left, y(tick), right, y(tick), "grid"), text(left - 8, y(tick) + 4, tick.toFixed(1), "", "end"));
    }
    categories.forEach((c, i) => svg.append(text(x(i), bottom + 20, c, "", i === 3 ? "end" : "middle")));
    svg.append(text((left + right) / 2, height - 6, "Training examples per component", "", "middle"));
    for (const { id, points } of series) {
      const d = points.map((p, i) => `${i ? "L" : "M"}${x(i)} ${y(p.value)}`).join("");
      svg.append(el("path", { d, class: `series stroke-${id}` }));
    }
    for (const { id, name, points } of series) {
      points.forEach((p, i) => dot(svg, x(i), y(p.value), `fill-${id} ring`, p.text, `${name}, ${p.label}`));
    }
    return svg;
  });
}

/** Vertical bars, with a dashed line before the first bar of the second series. */
export function columns(box, { items, ticks, boundary, label }) {
  mount(box, (width) => {
    const height = 300;
    const [left, top, bottom] = [48, 26, height - 26];
    const svg = canvas(width, height, label);
    const step = (width - left) / items.length;
    const y = (v) => bottom - (v / ticks.at(-1)) * (bottom - top);
    for (const tick of ticks) {
      svg.append(line(left, y(tick), width, y(tick), "grid"));
      svg.append(text(left - 8, y(tick) + 4, tick.toLocaleString("en"), "", "end"));
    }
    items.forEach((item, i) => {
      const barWidth = Math.min(24, step - 2);
      const [x, h] = [left + i * step + (step - barWidth) / 2, bottom - y(item.value)];
      const r = Math.min(4, h, barWidth / 2);
      const d = `M${x} ${bottom}v${r - h}q0 ${-r} ${r} ${-r}h${barWidth - 2 * r}q${r} 0 ${r} ${r}v${h - r}z`;
      const bar = el("path", { d, class: `fill-${item.series}` });
      const hit = el("rect", { x: left + i * step, y: top, width: step, height: bottom - top, class: "hit" });
      describe(hit, item.value.toLocaleString("en"), item.name);
      svg.append(bar, hit);
      if (i % 4 === 0) svg.append(text(x + barWidth / 2, height - 6, item.name, "", "middle"));
    });
    const at = left + boundary.index * step;
    svg.append(line(at, 14, at, bottom, "rule"), text(at - 6, 12, boundary.name, "", "end"));
    return svg;
  });
}

/** Horizontal bars with the value at the tip. */
export function bars(box, { items, label }) {
  mount(box, (width) => {
    const rowHeight = 24;
    const left = 142;
    const svg = canvas(width, items.length * rowHeight, label);
    const longest = Math.max(...items.map((i) => i.value));
    items.forEach((item, i) => {
      const w = Math.max(1.5, (item.value / longest) * (width - left - 56));
      const [y, r] = [i * rowHeight + 5, Math.min(4, w / 2)];
      const d = `M${left} ${y}h${w - r}q${r} 0 ${r} ${r}v${14 - 2 * r}q0 ${r} ${-r} ${r}h${r - w}z`;
      svg.append(
        text(left - 10, y + 12, item.name, "", "end"),
        el("path", { d, class: "fill-a" }),
        text(left + w + 7, y + 12, item.value.toLocaleString("en"), "value"),
      );
    });
    return svg;
  });
}

export function table(headings, rows) {
  const cell = (tag, content, scope) => el(tag, scope ? { scope } : {}, String(content));
  return el("table", {},
    el("thead", {}, el("tr", {}, ...headings.map((h) => cell("th", h, "col")))),
    el("tbody", {}, ...rows.map(([first, ...rest]) =>
      el("tr", {}, cell("th", first, "row"), ...rest.map((v) => cell("td", v))))));
}
