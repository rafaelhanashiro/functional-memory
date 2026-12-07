// The Notes page. Without a note in its address it lists the notes, most recently edited first,
// with the date each was last edited, and adds one under a chosen name. With ?note=<id> it shows
// that note: its name and when it was last edited, which "Edit note" renames (or deletes the note,
// after asking), and its text (notes/<id>.md), rendered, edited with the shared editor and saved
// through serve.py, which records when in notes/<id>.json.
import {dirty, element, failure, showEditor, showView} from "./editor.js";
import {mountDefinitions} from "./definitions.js";

const API = "api/notes";
const EMPTY = '<p class="empty">Nothing yet.</p>';
const LONG = {weekday: "long", month: "long", day: "numeric", year: "numeric"};
const SHORT = {weekday: "short", month: "short", day: "numeric", year: "numeric"};

// serve.py records each edit's time with its UTC offset; it shows as a date where the page is read.
const spell = (edited, options) => new Date(edited).toLocaleDateString("en-US", options);

// serve.py's notes API: the reply's JSON, or an error with its message.
async function call(method, url, body) {
  const response = await fetch(url, body === undefined ? {method, cache: "no-store"} : {
    method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(await failure(response));
  return response.status === 204 ? null : response.json();
}

// The list: a row per note, when it was last edited and its name, under the form that adds one.

async function listNotes() {
  const page = document.querySelector(".note-index");
  const form = page.querySelector(".new-note");
  const status = page.querySelector(".note-status");
  page.hidden = false;
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const body = {title: form.elements.title.value};
    for (const control of form.elements) control.disabled = true;
    try {
      const note = await call("POST", API, body);
      location.href = `notes.html?note=${note.id}`;
    } catch (error) {
      status.textContent = error.message;
      for (const control of form.elements) control.disabled = false;
    }
  });
  try {
    const {notes} = await call("GET", API);
    for (const note of notes) {
      const row = element("a", "note-row");
      row.href = `notes.html?note=${note.id}`;
      row.append(element("span", "note-row-date", spell(note.edited, SHORT)),
        element("span", "note-row-title", note.title));
      page.querySelector(".note-list").append(row);
    }
    if (!notes.length) status.textContent = "No notes yet.";
  } catch {
    status.textContent = "Could not load the notes.";
  }
}

// A note: its heading, the form that renames or deletes it, and its text.

async function showNote(id) {
  const page = document.querySelector(".note-page");
  const heading = page.querySelector(".page-title");
  const sheet = page.querySelector(".sheet");
  page.hidden = false;
  let note;
  try {
    note = (await call("GET", API)).notes.find((other) => other.id === id);
  } catch {
    heading.textContent = "Could not load this note";
    return;
  }
  if (!note) {
    heading.textContent = "No such note";
    return;
  }
  showHeading(page, note);
  editDetails(page, note);
  const path = `notes/${id}.md`;
  const open = (text) => {
    showView(sheet, text, {empty: EMPTY, onEdit: () => edit(text)});
    mountDefinitions(sheet.querySelector(".writeup-view"));
  };
  const edit = (text) => showEditor(sheet, {
    key: sheet, text, empty: EMPTY, imagesFor: "notes", close: open,
    save: async ({text: next}) => {
      if (next === text) return;
      const response = await fetch(path, {
        method: "PUT", body: next, headers: {"Content-Type": "text/markdown; charset=utf-8"},
      });
      if (!response.ok) throw new Error(await failure(response));
      Object.assign(note, await response.json());
      showHeading(page, note);
    },
  });
  fetch(path, {cache: "no-store"})
    .then((response) => {
      if (!response.ok) throw new Error(response.statusText);
      return response.text();
    })
    .then(open)
    .catch(() => { sheet.innerHTML = '<p class="empty">Could not load this note.</p>'; });
}

function showHeading(page, note) {
  const edited = page.querySelector(".note-edited");
  page.querySelector(".page-title").textContent = note.title;
  edited.textContent = `Last edited ${spell(note.edited, LONG)}`;
  edited.hidden = false;
  document.title = `${note.title} · Functional Memory`;
}

// "Edit note" swaps the heading for a form: the name, and Delete. Renaming keeps the note's files.
function editDetails(page, note) {
  const head = page.querySelector(".note-head");
  const form = page.querySelector(".note-details");
  const status = form.querySelector(".note-form-status");
  const close = () => {
    form.hidden = true;
    head.hidden = false;
  };
  const edit = head.querySelector('[data-action="edit"]');
  edit.hidden = false;
  edit.addEventListener("click", () => {
    form.elements.title.value = note.title;
    status.textContent = "";
    head.hidden = true;
    form.hidden = false;
    form.elements.title.focus();
  });
  form.querySelector('[data-action="cancel"]').addEventListener("click", close);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const title = form.elements.title.value.trim().replace(/\s+/g, " ");
    if (title === note.title) return close();
    try {
      Object.assign(note, await call("PATCH", `${API}/${note.id}`, {title}));
      showHeading(page, note);
      close();
    } catch (error) {
      status.textContent = error.message;
    }
  });
  form.querySelector('[data-action="delete"]').addEventListener("click", async () => {
    if (!confirm(`Delete "${note.title}"? This can't be undone.`)) return;
    try {
      await call("DELETE", `${API}/${note.id}`);
      dirty.clear();
      location.replace("notes.html");
    } catch (error) {
      status.textContent = error.message;
    }
  });
}

const id = new URLSearchParams(location.search).get("note");
if (id === null) listNotes();
else showNote(id);
