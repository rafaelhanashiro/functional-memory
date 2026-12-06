// The Learned polynomials page: one head at a time, drawn from data/diagnostics.json's learned_polynomials, which
// data/diagnostics.py copies from the capture run's pinned measurement. The buttons pick the head (kept in the URL
// as #head-N) and the checkboxes add or remove each curve.
import {html} from "./tables.js";

const SVG = "http://www.w3.org/2000/svg";
const STATIC = "#2563a6";
const FREE = "#d55e00";
const TAYLOR = "#38434f";
// The free fit is its mean and 10-90% band together; the histograms show the scores of the fits shown.
const CURVES = [
  {key: "static", label: "Static fit", color: STATIC, kind: "line"},
  {key: "free", label: "Free mean and 10–90%", color: FREE, kind: "line-band"},
  {key: "taylor", label: "Fixed Taylor", color: TAYLOR, kind: "dashed"},
  {key: "scores", label: "Score histograms", color: STATIC, kind: "histogram"},
];
const POINTS = 401;

function svg(tag, attributes = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

// p(z) = sum_r c_r z^r by Horner's rule.
const polynomial = (coefficients, z) => coefficients.reduceRight((value, coefficient) => value * z + coefficient, 0);

// Round 1-2-5 ticks covering [low, high], at most about `count` of them.
function ticks(low, high, count) {
  const magnitude = 10 ** Math.floor(Math.log10((high - low) / count));
  const step = [1, 2, 5, 10].map((factor) => factor * magnitude).find((candidate) => (high - low) / candidate <= count);
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const values = [];
  for (let value = Math.ceil(low / step) * step; value <= high + step * 1e-9; value += step) values.push(value);
  return values.map((value) => ({value, label: value.toFixed(digits).replace(/^-(?=0(\.0*)?$)/, "").replace("-", "−")}));
}

function swatch(curve) {
  const icon = svg("svg", {width: 26, height: 14, viewBox: "0 0 26 14", "aria-hidden": "true"});
  if (curve.kind === "line-band") {
    icon.append(svg("rect", {x: 1, y: 2, width: 24, height: 10, fill: curve.color, "fill-opacity": 0.22}),
                svg("line", {x1: 1, x2: 25, y1: 7, y2: 7, stroke: curve.color, "stroke-width": 2.6}));
  } else if (curve.kind === "histogram") {
    icon.append(svg("path", {d: "M1 13V8H7V3H13V6H19V10H25V13Z", fill: STATIC, "fill-opacity": 0.25}),
                svg("path", {d: "M1 13V10H7V6H13V4H19V9H25V13Z", fill: FREE, "fill-opacity": 0.25}));
  } else {
    icon.append(svg("line", {x1: 1, x2: 25, y1: 7, y2: 7, stroke: curve.color, "stroke-width": curve.kind === "dashed" ? 2 : 2.6,
      "stroke-dasharray": curve.kind === "dashed" ? "5 3" : "none"}));
  }
  return icon;
}

function chart(data, head, shown) {
  const width = 960;
  const height = 560;
  const margin = {left: 82, right: 28, top: 44, bottom: 58};
  const fits = [["static", STATIC], ["free", FREE]].filter(([fit]) => shown.has(fit));
  const histogram = shown.has("scores") && fits.length ? 92 : 0;
  const gap = histogram ? 16 : 0;
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom - histogram - gap;
  const [low, high] = head.score_range;
  const x = (z) => margin.left + (z - low) / (high - low) * plotWidth;
  const along = (count) => Array.from({length: count}, (_, index) => low + (high - low) * index / (count - 1));
  const grid = along(POINTS);
  const band = along(head.free_band[0].length);
  const lines = Object.fromEntries(["static", "free_mean", "taylor"].map((key) => [key, grid.map((z) => polynomial(head[key], z))]));
  const series = {static: lines.static, free: [...lines.free_mean, ...head.free_band[0], ...head.free_band[1]],
                  taylor: lines.taylor};
  // The vertical range fits the curves shown, or every curve while none is.
  const keys = Object.keys(series).filter((key) => shown.has(key));
  const values = (keys.length ? keys : Object.keys(series)).flatMap((key) => series[key]);
  const pad = Math.max((Math.max(...values) - Math.min(...values)) * 0.08, 0.01);
  const bottom = Math.min(...values) - pad;
  const top = Math.max(...values) + pad;
  const y = (value) => margin.top + (top - value) / (top - bottom) * plotHeight;
  const plot = svg("svg", {viewBox: `0 0 ${width} ${height}`, role: "img", class: "chart",
    "aria-label": `Learned polynomials of head ${head.head}, layer ${data.layer} of ${data.layers}`});

  for (const tick of ticks(bottom, top, 6)) {
    plot.append(svg("line", {x1: margin.left, x2: margin.left + plotWidth, y1: y(tick.value), y2: y(tick.value), class: "grid"}),
                svg("text", {x: margin.left - 12, y: y(tick.value) + 5, class: "tick", "text-anchor": "end"}, tick.label));
  }
  if (bottom < 0 && top > 0) plot.append(svg("line", {x1: margin.left, x2: margin.left + plotWidth, y1: y(0), y2: y(0), class: "zero"}));
  const clip = svg("clipPath", {id: "poly-plot"});
  clip.append(svg("rect", {x: margin.left, y: margin.top, width: plotWidth, height: plotHeight}));
  const defs = svg("defs");
  defs.append(clip);
  plot.append(defs);
  const curves = svg("g", {"clip-path": "url(#poly-plot)"});
  if (shown.has("free")) {
    const [lower, upper] = head.free_band;
    const edge = (points, values) => points.map((z, index) => `${x(z).toFixed(1)},${y(values[index]).toFixed(1)}`);
    curves.append(svg("polygon", {points: [...edge(band, upper), ...edge(band, lower).reverse()].join(" "),
      fill: FREE, "fill-opacity": 0.2}));
  }
  for (const [toggle, line, color, style] of [["static", "static", STATIC, "curve"], ["free", "free_mean", FREE, "curve"],
                                               ["taylor", "taylor", TAYLOR, "curve dashed"]]) {
    if (!shown.has(toggle)) continue;
    const path = grid.map((z, index) => `${index ? "L" : "M"}${x(z).toFixed(1)} ${y(lines[line][index]).toFixed(1)}`).join("");
    curves.append(svg("path", {d: path, stroke: color, class: style}));
  }
  plot.append(curves);
  plot.append(svg("path", {d: `M${margin.left} ${margin.top}V${margin.top + plotHeight}H${margin.left + plotWidth}`, class: "axis"}));

  // The score density of each fit shown, under the polynomials and on the same horizontal axis.
  const axisTop = margin.top + plotHeight + gap + histogram;
  if (histogram) {
    const stripTop = margin.top + plotHeight + gap;
    const counts = head.score_counts;
    const binWidth = (high - low) / counts.static.length;
    const density = Object.fromEntries(fits.map(([fit]) =>
      [fit, counts[fit].map((count) => count / (data.causal_pairs * binWidth))]));
    const peak = Math.max(...Object.values(density).flat());
    for (const [fit, color] of fits) {
      let path = `M${x(low).toFixed(1)} ${axisTop}`;
      density[fit].forEach((value, index) => {
        const level = (axisTop - value / peak * histogram).toFixed(1);
        path += `V${level}H${x(low + binWidth * (index + 1)).toFixed(1)}`;
      });
      plot.append(svg("path", {d: `${path}V${axisTop}Z`, fill: color, "fill-opacity": 0.23, stroke: color, "stroke-width": 1}));
    }
    plot.append(svg("path", {d: `M${margin.left} ${stripTop}V${axisTop}H${margin.left + plotWidth}`, class: "axis"}),
                svg("text", {x: margin.left - 12, y: stripTop + histogram / 2 + 5, class: "tick", "text-anchor": "end"}, "Scores"));
  }
  for (const tick of ticks(low, high, 8)) {
    plot.append(svg("line", {x1: x(tick.value), x2: x(tick.value), y1: axisTop, y2: axisTop + 6, class: "axis"}),
                svg("text", {x: x(tick.value), y: axisTop + 24, class: "tick", "text-anchor": "middle"}, tick.label));
  }
  const xTitle = svg("text", {x: margin.left + plotWidth / 2, y: height - 10, class: "axis-title", "text-anchor": "middle"});
  xTitle.append("Attention score ", svg("tspan", {"font-style": "italic"}, "z"));
  const yTitle = svg("text", {x: 0, y: 0, class: "axis-title", "text-anchor": "middle",
    transform: `translate(24 ${margin.top + plotHeight / 2}) rotate(-90)`});
  yTitle.append(svg("tspan", {"font-style": "italic"}, "p"), "(", svg("tspan", {"font-style": "italic"}, "z"), ") / RMS");
  plot.append(xTitle, yTitle,
              svg("text", {x: margin.left, y: 26, class: "head-title"}, `Head ${head.head}`),
              svg("text", {x: margin.left + plotWidth, y: 26, class: "tick", "text-anchor": "end"},
                  `Layer ${data.layer} of ${data.layers}`));
  return plot;
}

function mount(host, data) {
  const fromHash = () => {
    const head = Number((location.hash.match(/^#head-(\d+)$/) || [])[1]);
    return data.heads.some((item) => item.head === head) ? head : null;
  };
  const state = {head: fromHash() ?? data.heads[0].head, shown: new Set(CURVES.map((curve) => curve.key))};
  const heads = html("div", "poly-heads");
  heads.setAttribute("role", "group");
  heads.setAttribute("aria-label", "Head");
  heads.append(html("span", "poly-label", "Head"));
  const buttons = data.heads.map((head) => {
    const button = html("button", "poly-head", String(head.head));
    button.type = "button";
    button.addEventListener("click", () => {
      state.head = head.head;
      history.replaceState(null, "", `#head-${head.head}`);
      draw();
    });
    heads.append(button);
    return button;
  });
  const curves = html("div", "poly-curves");
  curves.setAttribute("role", "group");
  curves.setAttribute("aria-label", "Curves");
  for (const curve of CURVES) {
    const toggle = html("label", "poly-curve");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = state.shown.has(curve.key);
    box.addEventListener("change", () => {
      if (box.checked) state.shown.add(curve.key);
      else state.shown.delete(curve.key);
      draw();
    });
    toggle.append(box, swatch(curve), html("span", "", curve.label));
    curves.append(toggle);
  }
  const wrap = html("div", "chart-wrap");
  const caption = html("p", "table-caption",
    `Layer ${data.layer} of ${data.layers}, one sequence of ${data.positions.toLocaleString("en-US")} tokens. ` +
    "Each polynomial is divided by its RMS over both models' pooled scores. The free fit's coefficients vary with the " +
    "query position: its mean and 10–90% band. Score histograms: the scores of the fits shown, the static fit's in blue " +
    "and the free fit's in orange.");
  function draw() {
    buttons.forEach((button, index) => button.setAttribute("aria-pressed", String(data.heads[index].head === state.head)));
    wrap.replaceChildren(chart(data, data.heads.find((head) => head.head === state.head), state.shown));
  }
  host.replaceChildren(html("div", "poly-controls"), wrap, caption);
  host.firstChild.append(heads, curves);
  window.addEventListener("hashchange", () => {
    const head = fromHash();
    if (head !== null && head !== state.head) {
      state.head = head;
      draw();
    }
  });
  draw();
}

const host = document.querySelector("[data-learned-polynomials]");
fetch("data/diagnostics.json", {cache: "no-store"})
  .then((response) => {
    if (!response.ok) throw new Error(response.statusText);
    return response.json();
  })
  .then((data) => mount(host, data.learned_polynomials))
  .catch(() => host.replaceChildren(html("p", "empty", "Could not load the learned polynomials.")));
