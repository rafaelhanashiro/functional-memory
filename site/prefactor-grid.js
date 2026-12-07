// The Inputs and prefactors page's grid: the runs of the page's tables by input (rows) and prefactor (columns), for
// one kernel, core and degree at a time, each value against exp's. parametrizations.py writes the cells as
// prefactor_grid.
import {html, table} from "./tables.js";

// A diverging tint from the validated palette: blue below exp, red above, deepest FULL percent from it.
const BETTER = [42, 120, 214];
const WORSE = [227, 73, 72];
const FULL = 3;

function tint(percent) {
  if (!percent) return "";
  const [r, g, b] = percent < 0 ? BETTER : WORSE;
  return `rgba(${r}, ${g}, ${b}, ${(0.06 + 0.22 * Math.min(Math.abs(percent), FULL) / FULL).toFixed(3)})`;
}

// A labeled segmented control whose buttons call pick with their key.
function control(label, options, selected, pick) {
  const wrap = html("div", "grid-control");
  const tabs = html("div", "setting-tabs");
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", label);
  for (const option of options) {
    const button = html("button", "setting-tab", option.label);
    button.type = "button";
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(option.key === selected));
    button.disabled = Boolean(option.disabled);
    button.addEventListener("click", () => pick(option.key));
    tabs.append(button);
  }
  wrap.append(html("span", "grid-control-label", label), tabs);
  return wrap;
}

function mount(host, data) {
  const state = {kernel: "query", core: "h", degree: 8};
  const degrees = () => new Set(data.cells.filter((cell) => cell.kernel === state.kernel && cell.core === state.core)
    .map((cell) => cell.degree));

  function update(change) {
    Object.assign(state, change);
    if (state.kernel !== "exp" && !degrees().has(state.degree)) {
      state.degree = degrees().has(8) ? 8 : Math.min(...degrees());
    }
    draw();
  }

  function draw() {
    const exp = state.kernel === "exp";
    const shown = data.cells.filter((cell) => cell.kernel === state.kernel
      && (exp || (cell.core === state.core && cell.degree === state.degree)));
    const find = (input, prefactor) => shown.find((cell) => cell.input === input && cell.prefactor === prefactor);
    const lowest = Math.min(...shown.map((cell) => Number(cell.text)));
    const controls = html("div", "grid-controls");
    controls.append(control("Kernel", data.kernels, state.kernel, (key) => update({kernel: key})));
    if (!exp) {
      const available = degrees();
      controls.append(control("Core", data.cores, state.core, (key) => update({core: key})),
        control("Degree", data.degrees.map((degree) => ({key: degree, label: `<var>m</var> = ${degree}`,
          disabled: !available.has(degree)})), state.degree, (key) => update({degree: key})));
    }
    const rows = data.inputs.map((input) => [{text: input.label, label: true}, ...data.prefactors.map((prefactor) => {
      const cell = find(input.key, prefactor.key);
      return cell ? {text: `${cell.text} <span class="change">(${cell.change})</span>`, best: Number(cell.text) === lowest}
        : {text: "—", muted: true};
    })]);
    const grid = table(["Input \\ prefactor", ...data.prefactors.map((prefactor) => prefactor.label)], rows);
    const body = grid.querySelector("tbody");
    data.inputs.forEach((input, row) => data.prefactors.forEach((prefactor, column) => {
      const cell = find(input.key, prefactor.key);
      if (!cell) return;
      const node = body.rows[row].cells[column + 1];
      node.style.background = tint(cell.percent);
      node.title = `${cell.weight} · ${cell.run_id}`;
    }));
    const degree = exp ? "exp of the input under the prefactor" : `core degree <var>m</var> = ${state.degree}`;
    const caption = html("p", "table-caption", `PPL (% vs exp, ${data.exp}) at ${degree}, <var>d</var><sub>K</sub> = 64 `
      + "and the recipe's learning rate. Blue: below exp; red: above, deepest from 3% on. Hover a value for its "
      + "weight and run. —: not run.");
    host.replaceChildren(controls, grid, caption);
  }

  draw();
}

const host = document.querySelector("[data-prefactor-grid]");
if (host) {
  fetch("data/parametrizations.json", {cache: "no-store"})
    .then((response) => {
      if (!response.ok) throw new Error(response.statusText);
      return response.json();
    })
    .then((data) => mount(host, data.prefactor_grid))
    .catch(() => host.append(html("p", "empty", "Could not load the grid.")));
}
