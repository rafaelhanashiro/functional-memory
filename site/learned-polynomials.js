// The Learned polynomials page: one layer and head at a time, from data/learned-polynomials/ (index.json and one
// file per layer), which data/learned_polynomials.py writes from the capture run's pinned measurement. The buttons
// pick the layer and head (kept in the URL as #layer-L-head-H) and the checkboxes add or remove each model.
import {html} from "./tables.js";

const SVG = "http://www.w3.org/2000/svg";
const BLUE = "#2a78d6";
const ORANGE = "#eb6834";
const AQUA = "#1baf7a";
const MAGENTA = "#e87ba4";
const INK = "#27272a";
const GRAY = "#8b8b94";
const LIGHT_GRAY = "#a1a1aa";
const DASHED = "8 5";
// The hue follows the coefficients (static, free fit, query, SoS, e^s times SoS) and dashes mark degree 8; exp and
// fixed Taylor are gray references. `tag` names the curve on the chart.
const MODELS = [
  {role: "static_fit", row: "Degree 4", label: "Static fit", tag: "Static fit", color: BLUE},
  {role: "free_fit", row: "Degree 4", label: "Free fit", tag: "Free fit", color: ORANGE},
  {role: "query", row: "Degree 4", label: "Query", tag: "Query 4", color: AQUA},
  {role: "sos_m4", row: "Degree 4", label: "SoS", tag: "SoS 4", color: MAGENTA},
  {role: "exp_prefactor_sos_m4", row: "Degree 4", label: "eˢ h(z)", tag: "eˢ h(z) 4", color: INK},
  {role: "taylor", row: "Degree 4", label: "Fixed Taylor", tag: "Taylor 4", color: LIGHT_GRAY, dash: "2 4"},
  {role: "static_m8", row: "Degree 8", label: "Static", tag: "Static 8", color: BLUE, dash: DASHED},
  {role: "query_m8", row: "Degree 8", label: "Query", tag: "Query 8", color: AQUA, dash: DASHED},
  {role: "sos_m8", row: "Degree 8", label: "SoS", tag: "SoS 8", color: MAGENTA, dash: DASHED},
  {role: "exp_prefactor_sos_m8", row: "Degree 8", label: "eˢ h(z)", tag: "eˢ h(z) 8", color: INK, dash: DASHED},
  {role: "taylor_m8", row: "Degree 8", label: "Fixed Taylor", tag: "Taylor 8", color: LIGHT_GRAY, dash: DASHED},
  {role: "exp", row: "Reference", label: "Exp", tag: "Exp", color: GRAY},
];
const DESCRIPTIONS = {
  static_fit: "Static degree-4 coefficients fitted to a frozen static model's batch",
  free_fit: "Free degree-4 coefficients per sequence and query, fitted in-sample to a frozen fixed-Taylor model's batch",
  query: "Tanh query coefficients, degree 4",
  sos_m4: "Query sum of squares, degree 4, with W decay",
  exp_prefactor_sos_m4: "eˢ times a query sum of squares of degree 4 in z = softplus(s), with W decay",
  taylor: "Fixed Taylor coefficients 1/r!, degree 4",
  static_m8: "Static coefficients, degree 8",
  query_m8: "Tanh query coefficients, degree 8, with W decay",
  sos_m8: "Query sum of squares, degree 8, with W decay",
  exp_prefactor_sos_m8: "eˢ times a query sum of squares of degree 8 in z = softplus(s), with W decay",
  taylor_m8: "Fixed Taylor coefficients 1/r!, degree 8",
  exp: "Unnormalized exponential",
};
const SCORES = "scores";
const SHOWN = ["static_fit", "free_fit", "query", "taylor", SCORES];
const DEFAULT = {layer: 8, head: 1};
const LABEL_GAP = 17;

// A trained run's validation-best perplexity, or a fit's perplexity on the batch it was fitted to.
const perplexity = (run) => run.source === "trained" ? run.perplexity.toFixed(3) : `fit ${run.fit_perplexity.toFixed(3)}`;

function svg(tag, attributes = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

// Round 1-2-5 ticks covering [low, high], at most about `count` of them.
function ticks(low, high, count) {
  const magnitude = 10 ** Math.floor(Math.log10((high - low) / count));
  const step = [1, 2, 5, 10].map((factor) => factor * magnitude).find((candidate) => (high - low) / candidate <= count);
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const values = [];
  for (let value = Math.ceil(low / step) * step; value <= high + step * 1e-9; value += step) values.push(value);
  return values.map((value) => ({value, label: value.toFixed(digits).replace(/^-(?=0(\.0*)?$)/, "").replace("-", "−")}));
}

function swatch(model, band) {
  const icon = svg("svg", {width: 26, height: 14, viewBox: "0 0 26 14", "aria-hidden": "true"});
  if (band) icon.append(svg("rect", {x: 1, y: 2, width: 24, height: 10, fill: model.color, "fill-opacity": 0.2}));
  icon.append(svg("line", {x1: 1, x2: 25, y1: 7, y2: 7, stroke: model.color, "stroke-width": 2.4,
                           "stroke-dasharray": model.dash ?? "none"}));
  return icon;
}

function histogramSwatch() {
  const icon = svg("svg", {width: 26, height: 14, viewBox: "0 0 26 14", "aria-hidden": "true"});
  icon.append(svg("path", {d: "M1 13V8H7V3H13V6H19V10H25V13Z", fill: GRAY, "fill-opacity": 0.3}));
  return icon;
}

// The score of each grid point of a measured curve.
const grid = (entry) => entry.mean.map((_, index) =>
  entry.range[0] + (entry.range[1] - entry.range[0]) * index / (entry.mean.length - 1));

// A curve's value at score s by linear interpolation, or null outside its range.
function valueAt(entry, s) {
  const [low, high] = entry.range;
  if (s < low || s > high) return null;
  const position = (s - low) / (high - low) * (entry.mean.length - 1);
  const index = Math.min(Math.floor(position), entry.mean.length - 2);
  const fraction = position - index;
  return entry.mean[index] * (1 - fraction) + entry.mean[index + 1] * fraction;
}

// Label heights near their curves' ends, at least LABEL_GAP apart and within [top, bottom].
function spread(wanted, top, bottom) {
  const order = wanted.map((value, index) => ({value, index})).sort((a, b) => a.value - b.value);
  const placed = order.map((item) => Math.min(Math.max(item.value, top), bottom));
  for (let index = 1; index < placed.length; index++) placed[index] = Math.max(placed[index], placed[index - 1] + LABEL_GAP);
  for (let index = placed.length - 1; index >= 0; index--) {
    placed[index] = Math.min(placed[index], index === placed.length - 1 ? bottom : placed[index + 1] - LABEL_GAP);
  }
  const result = new Array(wanted.length);
  order.forEach((item, index) => { result[item.index] = placed[index]; });
  return result;
}

function chart(index, layer, state, tip) {
  const width = 960;
  const height = 580;
  const margin = {left: 82, right: 190, top: 44, bottom: 58};
  const runs = Object.fromEntries(index.models.map((model) => [model.role, model]));
  const entry = (model) => layer.models[model.role][state.head - 1];
  const models = MODELS.filter((model) => layer.models[model.role]);
  const shown = models.filter((model) => state.shown.has(model.role));
  const histogram = state.shown.has(SCORES) && shown.length ? 92 : 0;
  const gap = histogram ? 16 : 0;
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom - histogram - gap;
  // The axes span the models shown, or every model while none is.
  const spanned = shown.length ? shown : models;
  const low = Math.min(...spanned.map((model) => entry(model).range[0]));
  const high = Math.max(...spanned.map((model) => entry(model).range[1]));
  const values = spanned.flatMap((model) => [...entry(model).mean, ...(entry(model).band ?? []).flat()]);
  const pad = Math.max((Math.max(...values) - Math.min(...values)) * 0.08, 0.01);
  const bottom = Math.min(...values) - pad;
  const top = Math.max(...values) + pad;
  const x = (s) => margin.left + (s - low) / (high - low) * plotWidth;
  const y = (value) => margin.top + (top - value) / (top - bottom) * plotHeight;
  const right = margin.left + plotWidth;
  const plot = svg("svg", {viewBox: `0 0 ${width} ${height}`, role: "img", class: "chart",
    "aria-label": `Learned weight functions of layer ${layer.layer}, head ${state.head}`});

  for (const tick of ticks(bottom, top, 6)) {
    plot.append(svg("line", {x1: margin.left, x2: right, y1: y(tick.value), y2: y(tick.value), class: "grid"}),
                svg("text", {x: margin.left - 12, y: y(tick.value) + 5, class: "tick", "text-anchor": "end"}, tick.label));
  }
  if (bottom < 0 && top > 0) plot.append(svg("line", {x1: margin.left, x2: right, y1: y(0), y2: y(0), class: "zero"}));
  const clip = svg("clipPath", {id: "poly-plot"});
  clip.append(svg("rect", {x: margin.left, y: margin.top, width: plotWidth, height: plotHeight}));
  const defs = svg("defs");
  defs.append(clip);
  plot.append(defs);
  const curves = svg("g", {"clip-path": "url(#poly-plot)"});
  // Bands first, so that every mean line stays on top.
  for (const model of shown) {
    const measured = entry(model);
    if (!measured.band) continue;
    const scores = grid(measured);
    const edge = (values) => scores.map((s, point) => `${x(s).toFixed(1)},${y(values[point]).toFixed(1)}`);
    curves.append(svg("polygon", {points: [...edge(measured.band[1]), ...edge(measured.band[0]).reverse()].join(" "),
      fill: model.color, "fill-opacity": 0.14}));
  }
  for (const model of shown) {
    const measured = entry(model);
    const path = grid(measured).map((s, point) => `${point ? "L" : "M"}${x(s).toFixed(1)} ${y(measured.mean[point]).toFixed(1)}`);
    curves.append(svg("path", {d: path.join(""), stroke: model.color, class: "curve",
                               "stroke-dasharray": model.dash ?? "none"}));
  }
  plot.append(curves);
  plot.append(svg("path", {d: `M${margin.left} ${margin.top}V${margin.top + plotHeight}H${right}`, class: "axis"}));

  // Each curve named in the right margin at its end's height, with a leader where the curve ends early.
  const ends = shown.map((model) => {
    const measured = entry(model);
    const last = measured.mean[measured.mean.length - 1];
    return {x: x(measured.range[1]), y: Math.min(Math.max(y(last), margin.top), margin.top + plotHeight)};
  });
  const heights = spread(ends.map((end) => end.y), margin.top + 4, margin.top + plotHeight);
  shown.forEach((model, position) => {
    const end = ends[position];
    const level = heights[position];
    if (right - end.x > 1 || Math.abs(level - end.y) > 1) {
      plot.append(svg("path", {d: `M${end.x.toFixed(1)} ${end.y.toFixed(1)}L${right + 4} ${level.toFixed(1)}`, class: "leader"}));
    }
    plot.append(svg("line", {x1: right + 6, x2: right + 22, y1: level, y2: level, stroke: model.color, "stroke-width": 2.4,
                             "stroke-dasharray": model.dash ?? "none"}),
                svg("text", {x: right + 27, y: level + 4.5, class: "direct-label"}, model.tag));
    plot.lastChild.append(svg("tspan", {class: "direct-ppl", dx: 7}, perplexity(runs[model.role])));
  });

  // The score density of each model shown, under the curves and on the same horizontal axis.
  const axisTop = margin.top + plotHeight + gap + histogram;
  if (histogram) {
    const stripTop = margin.top + plotHeight + gap;
    const densities = shown.map((model) => {
      const measured = entry(model);
      const binWidth = (measured.range[1] - measured.range[0]) / measured.counts.length;
      return {model, binWidth, values: measured.counts.map((count) => count / (index.causal_pairs * binWidth))};
    });
    const peak = Math.max(...densities.flatMap((density) => density.values));
    // Outlines carry each curve's dashes; fills fade once several overlap.
    const fill = densities.length > 3 ? 0.04 : 0.12;
    for (const {model, binWidth, values} of densities) {
      const start = entry(model).range[0];
      let path = `M${x(start).toFixed(1)} ${axisTop}`;
      values.forEach((value, bin) => {
        path += `V${(axisTop - value / peak * histogram).toFixed(1)}H${x(start + binWidth * (bin + 1)).toFixed(1)}`;
      });
      plot.append(svg("path", {d: `${path}V${axisTop}Z`, fill: model.color, "fill-opacity": fill, stroke: model.color,
                               "stroke-width": 1.2, "stroke-dasharray": model.dash ?? "none"}));
    }
    plot.append(svg("path", {d: `M${margin.left} ${stripTop}V${axisTop}H${right}`, class: "axis"}),
                svg("text", {x: margin.left - 12, y: stripTop + histogram / 2 + 5, class: "tick", "text-anchor": "end"}, "Scores"));
  }
  for (const tick of ticks(low, high, 8)) {
    plot.append(svg("line", {x1: x(tick.value), x2: x(tick.value), y1: axisTop, y2: axisTop + 6, class: "axis"}),
                svg("text", {x: x(tick.value), y: axisTop + 24, class: "tick", "text-anchor": "middle"}, tick.label));
  }
  const xTitle = svg("text", {x: margin.left + plotWidth / 2, y: height - 10, class: "axis-title", "text-anchor": "middle"});
  xTitle.append("Attention score ", svg("tspan", {"font-style": "italic"}, "s"));
  const yTitle = svg("text", {x: 0, y: 0, class: "axis-title", "text-anchor": "middle",
    transform: `translate(24 ${margin.top + plotHeight / 2}) rotate(-90)`});
  yTitle.append(svg("tspan", {"font-style": "italic"}, "w"), "(", svg("tspan", {"font-style": "italic"}, "s"), ") / RMS");
  plot.append(xTitle, yTitle,
              svg("text", {x: margin.left, y: 26, class: "head-title"}, `Layer ${layer.layer}, head ${state.head}`));

  // A crosshair reads every shown curve at the pointer's score.
  const crosshair = svg("line", {y1: margin.top, y2: axisTop, class: "crosshair", visibility: "hidden"});
  const target = svg("rect", {x: margin.left, y: margin.top, width: plotWidth, height: axisTop - margin.top,
                              fill: "transparent"});
  plot.append(crosshair, target);
  target.addEventListener("pointermove", (event) => {
    if (!shown.length) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(plot.getScreenCTM().inverse());
    const s = low + (point.x - margin.left) / plotWidth * (high - low);
    crosshair.setAttribute("x1", point.x);
    crosshair.setAttribute("x2", point.x);
    crosshair.setAttribute("visibility", "visible");
    const rows = shown.map((model) => ({model, value: valueAt(entry(model), s)})).filter((row) => row.value !== null);
    tip.replaceChildren(html("div", "poly-tip-score", `s = ${s.toFixed(2).replace("-", "−")}`));
    for (const {model, value} of rows) {
      const line = html("div", "poly-tip-row");
      line.append(swatch(model, false), html("span", "", model.tag),
                  html("span", "poly-tip-value", value.toPrecision(3).replace("-", "−")));
      tip.append(line);
    }
    if (!rows.length) tip.append(html("div", "poly-tip-row", "No model scores here"));
    const box = tip.parentElement.getBoundingClientRect();
    const left = event.clientX - box.left + tip.parentElement.scrollLeft;
    tip.hidden = false;
    tip.style.left = `${left + 16 + tip.offsetWidth > box.width ? left - 16 - tip.offsetWidth : left + 16}px`;
    tip.style.top = `${event.clientY - box.top + 12}px`;
  });
  target.addEventListener("pointerleave", () => {
    crosshair.setAttribute("visibility", "hidden");
    tip.hidden = true;
  });
  return plot;
}

function mount(host, index) {
  const info = Object.fromEntries(index.models.map((model) => [model.role, model]));
  const fromHash = () => {
    // #head-N, the page's earlier address, keeps the default layer.
    const match = location.hash.match(/^#(?:layer-(\d+)-)?head-(\d+)$/);
    const layer = match?.[1] === undefined ? DEFAULT.layer : Number(match[1]);
    const head = Number(match?.[2]);
    return match && layer >= 1 && layer <= index.layers && head >= 1 && head <= index.heads ? {layer, head} : null;
  };
  const state = {...DEFAULT, ...fromHash(), shown: new Set(SHOWN)};
  const cache = new Map();
  const load = (layer) => {
    if (!cache.has(layer)) {
      cache.set(layer, fetch(`data/learned-polynomials/layer-${String(layer).padStart(2, "0")}.json`, {cache: "no-store"})
        .then((response) => {
          if (!response.ok) throw new Error(response.statusText);
          return response.json();
        }));
    }
    return cache.get(layer);
  };

  function picker(name, count, key) {
    const row = html("div", "poly-row");
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", name);
    row.append(html("span", "poly-label", name));
    const buttons = Array.from({length: count}, (_, offset) => {
      const button = html("button", "poly-head", String(offset + 1));
      button.type = "button";
      button.addEventListener("click", () => {
        state[key] = offset + 1;
        history.replaceState(null, "", `#layer-${state.layer}-head-${state.head}`);
        draw();
      });
      row.append(button);
      return button;
    });
    return {row, update: () => buttons.forEach((button, offset) => button.setAttribute("aria-pressed", String(offset + 1 === state[key])))};
  }

  // Each row of several models has a box that shows or hides them all: checked when all are shown, mixed when some are.
  const boxes = new Map();
  const rows = [];
  function syncRows() {
    for (const {box, roles} of rows) {
      const shown = roles.filter((role) => state.shown.has(role)).length;
      box.checked = shown === roles.length;
      box.indeterminate = shown > 0 && shown < roles.length;
    }
  }

  function toggle(key, label, icon, title) {
    const item = html("label", "poly-curve");
    if (title) item.title = title;
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = state.shown.has(key);
    box.addEventListener("change", () => {
      if (box.checked) state.shown.add(key);
      else state.shown.delete(key);
      syncRows();
      draw();
    });
    boxes.set(key, box);
    item.append(box, icon, html("span", "", label));
    return item;
  }

  function rowToggle(name, roles) {
    const item = html("label", "poly-label poly-row-toggle");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.addEventListener("change", () => {
      const show = !roles.every((role) => state.shown.has(role));
      for (const role of roles) {
        if (show) state.shown.add(role);
        else state.shown.delete(role);
        boxes.get(role).checked = show;
      }
      syncRows();
      draw();
    });
    rows.push({box, roles});
    item.append(box, html("span", "", name));
    return item;
  }

  const layers = picker("Layer", index.layers, "layer");
  const heads = picker("Head", index.heads, "head");
  const controls = html("div", "poly-controls");
  controls.append(layers.row, heads.row);
  for (const row of [...new Set(MODELS.filter((model) => info[model.role]).map((model) => model.row))]) {
    const group = html("div", "poly-row");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", row);
    const members = MODELS.filter((item) => item.row === row && info[item.role]);
    group.append(members.length > 1 ? rowToggle(row, members.map((model) => model.role)) : html("span", "poly-label", row));
    for (const model of members) {
      const run = info[model.role];
      const source = run.source === "trained" ? `${run.run_id}, best PPL ${run.perplexity.toFixed(3)}`
        : `fit ${run.run_id} on ${run.parent_run_id}, PPL ${run.fit_perplexity.toFixed(3)} on the batch it fits`;
      group.append(toggle(model.role, model.label, swatch(model, run.coefficients === "per_query"),
                          `${DESCRIPTIONS[model.role]} (${source})`));
    }
    controls.append(group);
  }
  const scores = html("div", "poly-row");
  scores.append(html("span", "poly-label", "Scores"), toggle(SCORES, "Histograms", histogramSwatch()));
  controls.append(scores);
  syncRows();

  const wrap = html("div", "chart-wrap poly-chart");
  const tip = html("div", "poly-tip");
  tip.hidden = true;
  const figure = html("div", "poly-figure");
  wrap.append(figure, tip);
  const caption = html("p", "table-caption",
    `One sequence of ${index.positions.toLocaleString("en-US")} tokens. Each curve is a model's weight w(s) over its ` +
    "own 5–95% range of scores, divided by its RMS over those scores. Where the coefficients depend on the query, each " +
    "query's function is normalized on its own (head RMSNorm ignores a positive scale per query); the curve is their " +
    "mean, with the 10–90% band across queries. Solid: degree 4; dashed: degree 8 (in eˢ h(z), h is a sum of squares " +
    "in z = softplus(s)). Beside each name: its validation-best PPL, or for the two fits their PPL on the batch " +
    "they were fitted to. Histograms: the scores of the models shown. Hover a model's name for its run.");

  let drawn = 0;
  function draw() {
    layers.update();
    heads.update();
    const request = ++drawn;
    const {layer, head} = state;
    load(layer)
      .then((data) => {
        if (request !== drawn) return;
        tip.hidden = true;
        figure.replaceChildren(chart(index, data, {...state, head}, tip));
      })
      .catch(() => figure.replaceChildren(html("p", "empty", `Could not load layer ${layer}.`)));
  }
  host.replaceChildren(controls, wrap, caption);
  window.addEventListener("hashchange", () => {
    const position = fromHash();
    if (position && (position.layer !== state.layer || position.head !== state.head)) {
      Object.assign(state, position);
      draw();
    }
  });
  draw();
}

const host = document.querySelector("[data-learned-polynomials]");
fetch("data/learned-polynomials/index.json", {cache: "no-store"})
  .then((response) => {
    if (!response.ok) throw new Error(response.statusText);
    return response.json();
  })
  .then((index) => mount(host, index))
  .catch(() => host.replaceChildren(html("p", "empty", "Could not load the learned polynomials.")));
