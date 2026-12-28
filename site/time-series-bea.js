// Scores come from the pinned selection in results/time_series_bea.
const labels = {
  softmax: "Softmax",
  exp_hrms: "Exp + HeadRMSNorm",
  mos: "MoS",
  tpa_l1: "TPA (L1)",
  tpa_l2: "TPA (L2)",
  tpa_geom: "TPA (geometric L1–L2)",
};
const domain = document.querySelector("#domain");
const metric = document.querySelector("#metric");
const control = document.querySelector("#control");
const progress = document.querySelector("#progress");

function cell(row, text, scope) {
  const el = document.createElement(scope ? "th" : "td");
  if (scope) el.scope = scope;
  el.textContent = text;
  row.append(el);
  return el;
}

function score(row, value, best) {
  cell(row, value.toFixed(5)).classList.toggle("best", value === best);
}

function render(runs) {
  const key = metric.value;
  const title = metric.selectedOptions[0].text;
  const group = domain.value;
  const scores = run => group ? run.domains[group] : run.aggregate;
  const baseline = runs.find(run => run.model === control.value);
  const configs = Object.keys(baseline.configs).filter(id =>
    !group || baseline.configs[id].domain === group);
  const ranked = [...runs].sort((a, b) => scores(a)[key] - scores(b)[key]);
  const columns = [...document.querySelectorAll("[data-score]")];
  const best = columns.map(col => Math.min(...runs.map(run => scores(run)[col.dataset.score])));
  for (const col of columns) {
    if (col.dataset.score === key) col.setAttribute("aria-sort", "ascending");
    else col.removeAttribute("aria-sort");
  }

  const body = document.querySelector("#scores");
  body.replaceChildren();
  for (const run of ranked) {
    const row = body.insertRow();
    cell(row, labels[run.model], "row");
    columns.forEach((col, index) => score(row, scores(run)[col.dataset.score], best[index]));
    if (run === baseline) {
      cell(row, "Reference").className = "muted";
      cell(row, "—");
    } else {
      const change = 100 * (scores(run)[key] / scores(baseline)[key] - 1);
      const wins = configs.filter(id => run.configs[id][key] < baseline.configs[id][key]).length;
      cell(row, (change > 0 ? "+" : "") + change.toFixed(2) + "%");
      cell(row, wins + " / " + configs.length);
    }
  }
  document.querySelector("#summary").textContent =
    "Geometric means over " + configs.length + " configurations. Lower is better. " +
    "Change and wins compare " + title + " with " + labels[baseline.model] + ".";
  document.querySelector("#detail-label").textContent = title + " by configuration";
  const head = document.querySelector("#config-head");
  const detail = document.querySelector("#config-body");
  head.replaceChildren();
  detail.replaceChildren();
  const header = head.insertRow();
  cell(header, "Dataset / frequency / term", "col");
  cell(header, "Steps", "col");
  for (const run of ranked) cell(header, labels[run.model], "col");
  for (const id of configs) {
    const row = detail.insertRow();
    cell(row, id.split("/").join(" / "), "row");
    cell(row, baseline.configs[id].horizon);
    const values = ranked.map(run => run.configs[id][key]);
    const lowest = Math.min(...values);
    for (const value of values) score(row, value, lowest);
  }
  detail.parentElement.parentElement.scrollTop = 0;
}

async function load() {
  const response = await fetch("data/time-series-bea.json");
  if (!response.ok) throw new Error("GIFT-Eval data unavailable");
  const {runs} = await response.json();
  for (const name of Object.keys(runs[0].domains)) domain.add(new Option(name, name));
  for (const run of runs) control.add(new Option(labels[run.model], run.model));
  control.value = "softmax";
  for (const input of [domain, metric, control]) {
    input.addEventListener("change", () => render(runs));
  }
  render(runs);
  progress.hidden = true;
  document.querySelector("#comparison").hidden = false;
}

load().catch(error => {
  console.error(error);
  progress.textContent = "Could not load GIFT-Eval scores. Reload the page to try again.";
});
