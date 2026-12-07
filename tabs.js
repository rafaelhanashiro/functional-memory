// Simple segmented setting switcher for pages with multiple task variants.
// Clicking a .setting-tab[data-tab] button reveals the matching .tab-panel[data-panel]
// and updates the URL hash so each setting stays directly linkable.
for (const group of document.querySelectorAll(".setting-tabs")) {
  const tabs = [...group.querySelectorAll(".setting-tab[data-tab]")];
  const scope = group.parentElement;
  const panels = new Map(
    [...scope.querySelectorAll(":scope > .tab-panel[data-panel]")].map((el) => [el.dataset.panel, el]),
  );

  function select(id, updateHash) {
    if (!panels.has(id)) return;
    for (const tab of tabs) {
      const active = tab.dataset.tab === id;
      tab.setAttribute("aria-selected", active ? "true" : "false");
    }
    for (const [key, panel] of panels) {
      panel.hidden = key !== id;
    }
    if (updateHash) history.replaceState(null, "", `#${id}`);
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => select(tab.dataset.tab, true));
  }

  const initial = location.hash.slice(1);
  select(panels.has(initial) ? initial : tabs[0]?.dataset.tab, false);
}
