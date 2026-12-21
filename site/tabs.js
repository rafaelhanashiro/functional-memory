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
      tab.tabIndex = active ? 0 : -1;
    }
    for (const [key, panel] of panels) {
      panel.hidden = key !== id;
    }
    if (updateHash) history.replaceState(null, "", `#${id}`);
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => select(tab.dataset.tab, true));
  }

  group.addEventListener("keydown", (event) => {
    const index = tabs.indexOf(event.target);
    if (index < 0 || event.altKey || event.ctrlKey || event.metaKey) return;
    const next = {
      ArrowRight: (index + 1) % tabs.length,
      ArrowLeft: (index + tabs.length - 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    select(tabs[next].dataset.tab, true);
    tabs[next].focus();
  });

  function selectFromHash() {
    const id = location.hash.slice(1);
    const tab = tabs.find((button) => button.dataset.tab === id || button.dataset.alias?.split(/\s+/).includes(id));
    select((tab ?? tabs[0])?.dataset.tab, false);
  }
  window.addEventListener("hashchange", selectFromHash);
  selectFromHash();
}
