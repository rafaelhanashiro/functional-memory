// Result pages drawn from a data file that a generator in data/ writes: an element with
// data-source="data/<name>.json" and data-key="<page>" gets that page's sections, each an optional
// heading over its tables, whose cells the generator has already formatted (rows may be grouped
// under a label, and a table may carry a caption), with places for the user's text above and below
// them and the heading renamable (text.js); definitions in the cells show on hover (definitions.js).
import {mountDefinitions} from "./definitions.js";
import {html, table} from "./tables.js";
import {mountText, slot} from "./text.js";

function render(sections, host) {
  for (const part of sections) {
    const node = html("section", "result");
    if (part.title) {
      const heading = html("h2", "", part.title);
      heading.dataset.title = part.key;
      node.append(heading);
    }
    node.append(slot(part.key, "intro"));
    const tables = part.tables.map((spec) => {
      const wrap = table(spec.head, spec.rows, {compact: Boolean(spec.compact), grouped: Boolean(spec.grouped)});
      if (!spec.title && !spec.caption && !spec.summary) return wrap;
      const item = spec.summary ? html("details", "collapsible-section") : html("div", "table-item");
      if (spec.summary) item.append(html("summary", "", spec.summary));
      if (spec.title) item.append(html("h3", "", spec.title));
      item.append(wrap);
      if (spec.caption) item.append(html("p", "table-caption", spec.caption));
      return item;
    });
    if (part.selector) {
      const controls = html("div", "context-controls table-selector");
      const group = html("div");
      group.setAttribute("role", "radiogroup");
      group.setAttribute("aria-label", part.selector);
      tables.forEach((item, i) => {
        const label = html("label");
        const radio = html("input");
        radio.type = "radio";
        radio.name = part.key;
        radio.value = part.tables[i].choice;
        radio.checked = i === 0;
        item.hidden = !radio.checked;
        item.querySelector("table").setAttribute("aria-label", radio.value);
        radio.addEventListener("change", () => {
          for (const panel of tables) panel.hidden = panel !== item;
        });
        label.append(radio, html("span", "", radio.value));
        group.append(label);
      });
      controls.append(group);
      node.append(controls, ...tables);
    } else if (part.layout === "pair") {
      const pair = html("div", "table-pair");
      pair.append(...tables);
      node.append(pair);
    } else {
      node.append(...tables);
    }
    node.append(slot(`${part.key}-notes`));
    host.append(node);
  }
}

const tablesReady = Array.from(document.querySelectorAll("[data-source]"), (host) =>
  fetch(host.dataset.source, {cache: "no-store"})
    .then((response) => {
      if (!response.ok) throw new Error(response.statusText);
      return response.json();
    })
    .then(async (data) => {
      render(data[host.dataset.key], host);
      await mountText(host);
      mountDefinitions(host);
    })
    .catch(() => host.append(html("p", "empty", "Could not load the results.")))
);
// Tables and their introductions can change the height above a linked section.
Promise.all(tablesReady).then(() => document.querySelector("[data-source]:target, .coefficient-substeps .result:target")?.scrollIntoView());
