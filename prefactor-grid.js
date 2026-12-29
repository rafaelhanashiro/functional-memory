// The Inputs and prefactors page's grid: its runs by input (rows) and prefactor (columns), for one kernel, core and
// degree at a time, each value against exp's. Every value opens its run's settings in a side panel, with a table
// for each setting that was swept. parametrizations.py writes the cells as prefactor_grid.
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

// The side panel with a value's run: its settings by group, a "swept" mark on each setting that has a sweep, and
// one table per sweep, the run's own row marked and the lowest value in bold. One per page; hidden when closed.
function runDrawer() {
  const drawer = html("aside", "run-drawer");
  drawer.id = "run-drawer";
  drawer.hidden = true;
  drawer.setAttribute("aria-label", "Run settings");
  document.body.append(drawer);
  return drawer;
}

function sweepTable(sweep, run) {
  const values = sweep.rows.filter((row) => !row.failed).map((row) => Number(row.text));
  const lowest = Math.min(...values);
  const rows = sweep.rows.map((row) => [
    {text: row.run_id === run ? `${row.label}<span class="this-run">this run</span>` : row.label},
    {text: row.text, best: !row.failed && Number(row.text) === lowest, muted: row.failed},
    row.change ? {text: row.change} : {text: "—", muted: true}]);
  const block = html("section", "run-sweep");
  block.append(html("h4", "", sweep.title), table(sweep.head, rows, {compact: true}));
  return block;
}

function showRun(drawer, cell, context, close) {
  drawer.hidden = !cell;
  if (!cell) return;
  const button = html("button", "run-drawer-close", "×");
  button.type = "button";
  button.setAttribute("aria-label", "Close");
  button.addEventListener("click", close);
  const head = html("div", "run-drawer-head");
  head.append(html("h3", "run-drawer-title", cell.formula), button);
  const sweeps = new Map(cell.sweeps.map((sweep) => [sweep.key, sweepTable(sweep, cell.run_id)]));
  const parts = [head, html("p", "run-drawer-context", context)];
  for (const group of cell.settings) {
    const list = html("dl", "run-settings");
    for (const setting of group.rows) {
      const value = html("dd", "", setting.value);
      if (setting.sweep) {
        const mark = html("button", "swept-mark", "swept");
        mark.type = "button";
        mark.addEventListener("click", () => sweeps.get(setting.sweep).scrollIntoView?.({behavior: "smooth", block: "start"}));
        value.append(mark);
      }
      list.append(html("dt", "", setting.label), value);
    }
    parts.push(html("h4", "", group.title), list);
  }
  drawer.replaceChildren(...parts, ...sweeps.values());
  drawer.scrollTop = 0;
}

function mount(host, data) {
  const state = {kernel: "query", core: "h", degree: 8, selected: null};
  const drawer = runDrawer();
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
    const chosen = shown.find((cell) => cell.run_id === state.selected);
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
      const open = () => update({selected: cell === chosen ? null : cell.run_id});
      node.style.background = tint(cell.percent);
      node.classList.add("clickable");
      if (cell === chosen) node.classList.add("selected");
      node.tabIndex = 0;
      node.setAttribute("role", "button");
      node.setAttribute("aria-label", `${cell.weight}: ${cell.text}`);
      node.setAttribute("aria-expanded", String(cell === chosen));
      node.setAttribute("aria-controls", drawer.id);
      node.addEventListener("click", open);
      node.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        open();
      });
    }));
    host.replaceChildren(controls, grid);
    const kernel = data.kernels.find((option) => option.key === state.kernel).label;
    const core = data.cores.find((option) => option.key === state.core).label;
    showRun(drawer, chosen, exp ? kernel : `${kernel}, ${core}, core degree <var>m</var> = ${state.degree}`, close);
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
