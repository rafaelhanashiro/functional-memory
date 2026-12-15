// The home page's "Last updated" line: when what the site shows last changed, from data/updated.json,
// which publish.py writes into the public snapshot and serve.py answers from the checkout's history.
// The commit's own calendar date is shown, whatever the reader's time zone.
const line = document.querySelector("[data-updated]");

if (line) {
  fetch("data/updated.json", {cache: "no-store"})
    .then((response) => (response.ok ? response.json() : null))
    .then((stamp) => {
      if (!stamp?.updated) return;
      const [year, month, day] = stamp.updated.slice(0, 10).split("-").map(Number);
      const date = new Date(Date.UTC(year, month - 1, day, 12));
      line.textContent = `Last updated ${date.toLocaleDateString("en-US",
        {year: "numeric", month: "long", day: "numeric", timeZone: "UTC"})}`;
      line.hidden = false;
    })
    .catch(() => {});
}
