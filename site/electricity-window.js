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
