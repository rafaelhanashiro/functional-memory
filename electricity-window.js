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
    // The original, editable note describes the full-history comparison only.
    document.querySelector('[data-text="supervision-notes"]').hidden = hours !== fullHistory;
    const summary = document.querySelector(".context-summary");
    summary.hidden = hours === fullHistory;
    const gains = rows.map(([, last, every]) => 100 * (1 - every.value / last.value));
    summary.textContent = `At ${hours} hours, every-patch training lowered mean test sMSE by `
      + `${Math.min(...gains).toFixed(2)}% to ${Math.max(...gains).toFixed(2)}% across all four models.`;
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

fetch("data/time-series.json", {cache: "no-store"})
  .then((response) => {
    if (!response.ok) throw new Error(response.statusText);
    return response.json();
  })
  .then(({supervision}) => mountContexts(supervision))
  .catch(() => chart.replaceChildren(html("p", "empty", "Could not load the context comparison.")));
