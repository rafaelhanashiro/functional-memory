import {html, table} from "./tables.js";

// Each forecast starts just after the selected input patch, even within the history
// used by a later forecast. Hour labels count from the start of one sampled window.
const example = document.querySelector(".forecast-window");
const slider = example.querySelector("input");
const strip = example.querySelector(".patch-strip");
const patchHours = 8;
const targetHours = 96;
const targetBlocks = targetHours / patchHours;
const blocks = Array.from({length: Number(slider.max) + targetBlocks}, () => document.createElement("span"));
strip.append(...blocks);

function showWindow() {
  const patch = slider.valueAsNumber;
  const last = patch * patchHours;
  const history = `hours 1–${last}`;
  const target = `hours ${last + 1}–${last + targetHours}`;
  for (const [index, block] of blocks.entries()) {
    block.className = index < patch ? "observed" : index < patch + targetBlocks ? "forecast" : "";
  }
  example.querySelector("[data-position]").textContent = `${patch} of ${slider.max}`;
  example.querySelector("[data-history]").textContent = history;
  example.querySelector("[data-target]").textContent = target;
  slider.setAttribute("aria-valuetext", `Patch ${patch} of ${slider.max}, history ${history}, target ${target}`);
}

slider.addEventListener("input", showWindow);
showWindow();

// At evaluation the forecast stays put. Shortening L drops the oldest patches.
const chart = document.querySelector(".context-chart");
const fullHistory = Number(slider.max) * patchHours;
const controls = chart.querySelector('[role="radiogroup"]');
const scores = chart.querySelector("[data-scores]");

function mountContexts(contexts) {
  // Use a common zero-based axis for every selection, rounded up to a tenth.
  const values = contexts.flatMap(({ridge, rows}) => [
    ridge.value, ...rows.flatMap(([, last, every]) => [last.value, every.value]),
  ]);
  const max = Math.ceil(Math.max(...values) * 10) / 10;
  const position = (cell) => `${100 * cell.value / max}%`;

  function show({hours, ridge, rows}) {
    chart.querySelector("[data-window]").replaceChildren(
      html("span", "", `${hours / patchHours} patches · History ${fullHistory - hours + 1}–${fullHistory}`),
      html("span", "", ` → Forecast ${fullHistory + 1}–${fullHistory + targetHours}`),
    );
    const axis = `<span class="context-axis"><span>0</span>Test sMSE<span>${max.toFixed(2)}</span></span>`;
    const header = ["Attention", axis, "Final patch", "Every patch", "Change"];
    const body = rows.map(([name, last, every, change]) => [name, {text: ""}, last, every, change]);
    const grid = table(header, body);
    grid.style.setProperty("--ridge", position(ridge));
    const element = grid.querySelector("table");
    element.setAttribute("aria-label", `Test sMSE with ${hours} hours of history`);
    for (const [i, [, last, every]] of rows.entries()) {
      const plot = html("div", "context-bars");
      plot.setAttribute("aria-hidden", "true");
      for (const score of [last, every]) {
        const bar = html("span");
        bar.style.width = position(score);
        plot.append(bar);
      }
      element.tBodies[0].rows[i].cells[1].append(plot);
    }
    const reference = html("div", "context-ridge", `Ridge <strong>${ridge.text}</strong>`);
    scores.replaceChildren(grid, reference);
    const summary = document.querySelector(".context-summary");
    summary.hidden = false;
    const gains = rows.map(([, last, every]) => 100 * (1 - every.value / last.value));
    summary.textContent = `At ${hours} hours, every-patch training lowered mean test sMSE by `
      + `${Math.min(...gains).toFixed(2)}% to ${Math.max(...gains).toFixed(2)}% across all ${rows.length} models.`;
  }

  for (const context of contexts) {
    const label = html("label");
    const radio = html("input");
    radio.type = "radio";
    radio.name = "test-context";
    radio.value = context.hours;
    radio.checked = context.hours === fullHistory;
    radio.addEventListener("change", () => show(context));
    label.append(radio, html("span", "", `${context.hours} h`));
    controls.append(label);
    if (radio.checked) show(context);
  }
}

// Each plotted value uses the matched seeds at that size. The generator computes
// the interval before rounding and supplies the lowest-mean choices in each group.
function mountEffects({models, references, sizes}) {
  const model = document.querySelector("[data-model]");
  const baseline = document.querySelector("[data-baseline]");
  for (const [select, names] of [[model, models], [baseline, references]]) {
    for (const [key, name] of Object.entries(names)) {
      select.add(new Option(html("span", "", name).textContent, key));
    }
  }
  const percent = new Intl.NumberFormat("en", {
    minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero",
  });
  const fmt = x => percent.format(x).replace("-", "−") + "%";

  function show() {
    const points = sizes.map(item => {
      const left = model.value || item.polynomial;
      const right = baseline.value || item.baseline;
      return {...item.pairs[left][right], size: item.size, seeds: item.seeds,
              pair: models[left] + " vs. " + references[right]};
    });
    const limit = Math.ceil(Math.max(1, ...points.flatMap(p => [Math.abs(p.low), Math.abs(p.high)])));
    const position = x => `${50 + 50 * x / limit}%`;
    const axis = `<span class="effect-axis" aria-hidden="true"><span>−${limit}%</span><span>0</span><span>+${limit}%</span></span>`;
    const rows = points.map(p => [
      {text: `<strong>${p.size}</strong><span class="effect-pair">${p.pair}</span>`},
      {text: fmt(p.gain)}, {text: ""}, {text: `${fmt(p.low)} to ${fmt(p.high)}`},
      {text: `${p.wins}/${p.seeds}`},
    ]);
    const grid = table(["Comparison", "Reduction", axis, "95% interval", "Wins"], rows);
    const element = grid.querySelector("table");
    element.setAttribute("aria-label", "Paired reduction in test sMSE by model size");
    for (const [i, point] of points.entries()) {
      const plot = html("div", "effect-range");
      plot.setAttribute("aria-hidden", "true");
      plot.style.setProperty("--low", position(point.low));
      plot.style.setProperty("--high", position(point.high));
      plot.style.setProperty("--mean", position(point.gain));
      element.tBodies[0].rows[i].cells[2].append(plot);
    }
    effects.replaceChildren(grid);
  }
  // The default polynomial can itself be L2. Keep the two sides distinct.
  model.addEventListener("change", () => {
    if (baseline.value === "b1" && (!model.value || model.value === "b1")) baseline.value = "";
    show();
  });
  baseline.addEventListener("change", () => {
    if (baseline.value === "b1" && (!model.value || model.value === "b1")) model.value = "b1_l1";
    show();
  });
  show();
}

const effects = document.querySelector("[data-effects]");
const data = fetch("data/time-series.json", {cache: "no-store"}).then((response) => {
  if (!response.ok) throw new Error(response.statusText);
  return response.json();
});
data.then(({supervision}) => mountContexts(supervision))
  .catch(() => chart.replaceChildren(html("p", "empty", "Could not load the context comparison.")));
data.then(({reductions}) => mountEffects(reductions))
  .catch(() => effects.replaceChildren(html("p", "empty", "Could not load the paired comparisons.")));
