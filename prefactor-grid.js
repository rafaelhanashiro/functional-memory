// The Inputs and prefactors page's grid: its runs by input (rows) and prefactor (columns), for one kernel, core and
// degree at a time, each value against exp's. A value with a learning-rate sweep opens it in a side panel.
// parametrizations.py writes the cells as prefactor_grid.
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

// The side panel showing a value's learning-rate sweep: its value at every multiple of the recipe's rate it ran at,
// each against exp at the same multiple, the lowest in bold. One per page, outside the grid; hidden when closed.
function sweepDrawer() {
  const drawer = html("aside", "sweep-drawer");
  drawer.id = "sweep-drawer";
  drawer.hidden = true;
  drawer.setAttribute("aria-label", "Learning-rate sweep");
  document.body.append(drawer);
  return drawer;
}

function showSweep(drawer, cell, context, close) {
  drawer.hidden = !cell;
  if (!cell) return;
  const lowest = Math.min(...cell.sweep.map((entry) => Number(entry.text)));
  const rows = cell.sweep.map((entry) => [{text: entry.rate}, {text: entry.text, best: Number(entry.text) === lowest},
    entry.change ? {text: entry.change} : {text: "—", muted: true}]);
  const button = html("button", "sweep-drawer-close", "×");
  button.type = "button";
  button.setAttribute("aria-label", "Close");
  button.addEventListener("click", close);
  const head = html("div", "sweep-drawer-head");
  head.append(html("h3", "sweep-drawer-title", `Learning-rate sweep<br>${cell.formula}`), button);
  drawer.replaceChildren(head, html("p", "sweep-drawer-context", context),
    table(["Learning rate", "PPL", "vs exp"], rows, {compact: true}),
    html("p", "table-caption", "Validation-best PPL at <var>d</var><sub>K</sub> = 64, against exp at the same rate; "
      + "rates are multiples of the recipe's learning rate. Bold: the lowest."));
}

function mount(host, data) {
  const state = {kernel: "query", core: "h", degree: 8, selected: null};
  const drawer = sweepDrawer();
  const close = () => update({selected: null});
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.selected) close();
  });
  const degrees = () => new Set(data.cells.filter((cell) => cell.kernel === state.kernel && cell.core === state.core)
    .map((cell) => cell.degree));
  const cores = () => new Set(data.cells.filter((cell) => cell.kernel === state.kernel).map((cell) => cell.core));

  function update(change) {
    Object.assign(state, change);
    if (state.kernel !== "exp" && !cores().has(state.core)) state.core = cores().has("h") ? "h" : [...cores()][0];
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
    const chosen = shown.find((cell) => cell.sweep && cell.run_id === state.selected);
    if (!chosen) state.selected = null;
    // A value trained at another rate is marked and never the lowest.
    const lowest = Math.min(...shown.filter((cell) => !cell.rate).map((cell) => Number(cell.text)));
    const controls = html("div", "grid-controls");
    controls.append(control("Kernel", data.kernels, state.kernel, (key) => update({kernel: key})));
    if (!exp) {
      const available = degrees();
      controls.append(control("Core", data.cores.map((core) => ({...core, disabled: !cores().has(core.key)})),
          state.core, (key) => update({core: key})),
        control("Degree", data.degrees.map((degree) => ({key: degree, label: `<var>m</var> = ${degree}`,
          disabled: !available.has(degree)})), state.degree, (key) => update({degree: key})));
    }
    const rows = data.inputs.map((input) => [{text: input.label, label: true}, ...data.prefactors.map((prefactor) => {
      const cell = find(input.key, prefactor.key);
      if (!cell) return {text: "—", muted: true};
      return {text: `${cell.text}${cell.rate ? "†" : ""}<br><span class="change">(${cell.change})</span>`,
        best: !cell.rate && Number(cell.text) === lowest};
    })]);
    const grid = table(["Input \\ prefactor", ...data.prefactors.map((prefactor) => prefactor.label)], rows);
    const body = grid.querySelector("tbody");
    data.inputs.forEach((input, row) => data.prefactors.forEach((prefactor, column) => {
      const cell = find(input.key, prefactor.key);
      if (!cell) return;
      const node = body.rows[row].cells[column + 1];
      node.style.background = tint(cell.percent);
      node.title = `${cell.weight} · ${cell.run_id}`;
      if (!cell.sweep) return;
      const open = () => update({selected: cell === chosen ? null : cell.run_id});
      node.classList.add("has-sweep");
      if (cell === chosen) node.classList.add("selected");
      node.tabIndex = 0;
      node.setAttribute("role", "button");
      node.setAttribute("aria-expanded", String(cell === chosen));
      node.setAttribute("aria-controls", drawer.id);
      node.addEventListener("click", open);
      node.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        open();
      });
    }));
    const notes = exp ? ["Exp: e to the input, times the prefactor."] : [
      "sp(<var>s</var>) on the sp(<var>s</var>) input raises the total degree to <var>m</var> + 1 (* in a tooltip).",
      ...(state.kernel === "query" && state.core === "h"
        ? ["The <var>h</var>(<var>e</var><sup><var>s</var></sup>) cores start at <var>h</var> = "
          + "(<var>e</var><sup><var>s</var></sup>)<sup>2</sup> + 10<sup>−4</sup>."] : []),
      ...(state.kernel === "taylor" ? ["Taylor: the fixed Taylor polynomial <var>T</var><sub><var>m</var></sub>, "
        + "coefficients 1/<var>r</var>!, with nothing learned."] : []),
      ...(state.degree === 16 ? ["<var>m</var> = 16 ran on the blocked kernel."] : []),
      ...(shown.some((cell) => cell.rate) ? [`†: trained at twice the rate, against exp at twice the rate (${data.exp_double}).`]
        : [])];
    if (shown.some((cell) => cell.sweep)) notes.push("Underlined values open their learning-rate sweep in a side panel.");
    const degree = exp ? "" : ` at core degree <var>m</var> = ${state.degree}`;
    const caption = html("p", "table-caption", `PPL (% vs exp, ${data.exp})${degree}, <var>d</var><sub>K</sub> = 64 `
      + "and the recipe's learning rate. sp = softplus; swish(<var>s</var>) = <var>s</var> sigmoid(<var>s</var>). "
      + `${notes.join(" ")} Blue: below exp; red: above, deepest from 3% on. Hover a value for its weight and run. `
      + "—: not run.");
    host.replaceChildren(controls, grid, caption);
    const kernel = data.kernels.find((option) => option.key === state.kernel).label;
    const core = data.cores.find((option) => option.key === state.core).label;
    showSweep(drawer, chosen, exp ? kernel : `${kernel}, ${core}, core degree <var>m</var> = ${state.degree}`, close);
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
