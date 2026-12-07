// Show inline definitions on hover or focus and pin them on click. Pages whose definitions come with
// their data (results.js) mount them once drawn.
const mounted = new WeakSet();

export function mountDefinitions(root = document) {
  for (const popup of root.querySelectorAll(".definition-popup[popover]")) {
    if (mounted.has(popup)) continue;
    mounted.add(popup);
    define(popup, root);
  }
}

function define(popup, root) {
  const selector = `.definition-term[popovertarget="${CSS.escape(popup.id)}"]`;
  let anchor;
  let pinned = false;
  let closeTimer;

  function position() {
    if (!anchor) return;
    const rect = anchor.getBoundingClientRect();
    const left = Math.min(rect.left, document.documentElement.clientWidth - popup.offsetWidth - 8);
    const fitsBelow = rect.bottom + 4 + popup.offsetHeight <= window.innerHeight - 8;
    popup.style.left = `${Math.max(8, left)}px`;
    popup.style.top = `${Math.max(8, fitsBelow ? rect.bottom + 4 : rect.top - popup.offsetHeight - 4)}px`;
  }

  function show(term) {
    clearTimeout(closeTimer);
    anchor = term;
    popup.showPopover();
    position();
  }

  function leave() {
    clearTimeout(closeTimer);
    // Leave time to cross the gap between the term and its definition.
    closeTimer = setTimeout(() => {
      if (!pinned && !anchor?.matches(":focus-visible") && !popup.matches(":hover")) popup.hidePopover();
    }, 180);
  }

  root.addEventListener("pointerover", (event) => {
    const term = event.target.closest(selector);
    if (term && event.pointerType !== "touch" && !pinned) show(term);
  });
  root.addEventListener("pointerout", (event) => {
    if (event.target.closest(selector)) leave();
  });
  popup.addEventListener("pointerenter", () => clearTimeout(closeTimer));
  popup.addEventListener("pointerleave", leave);
  root.addEventListener("focusin", (event) => {
    const term = event.target.closest(selector);
    if (term?.matches(":focus-visible")) show(term);
  });
  root.addEventListener("focusout", (event) => {
    if (event.target === anchor && event.relatedTarget) {
      pinned = false;
      leave();
    }
  });
  root.addEventListener("click", (event) => {
    const term = event.target.closest(selector);
    if (!term || event.defaultPrevented) return;
    event.preventDefault();
    if (pinned && term === anchor) popup.hidePopover();
    else {
      show(term);
      pinned = true;
    }
  });
  // Escape and outside clicks use the popover's native dismissal.
  popup.addEventListener("beforetoggle", (event) => {
    if (event.newState === "closed") {
      window.removeEventListener("scroll", position, true);
      window.removeEventListener("resize", position);
      clearTimeout(closeTimer);
      anchor = null;
      pinned = false;
    } else {
      window.addEventListener("scroll", position, true);
      window.addEventListener("resize", position);
    }
  });
}

mountDefinitions();
