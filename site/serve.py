"""Serve the results site on Kennel's loopback interface and save the user's edits.

The login node is shared and every user can reach 127.0.0.1, so on Linux only connections
from this server's own Unix user are answered (elsewhere, such as on a laptop, there is no
/proc/net/tcp to check and every local connection is answered). Besides static files it
accepts:

    PUT    /literature/<id>.md      replace an existing write-up with the request body
    PUT    /meeting/<date>-agenda.md, /meeting/<date>-notes.md
                                    likewise a meeting's agenda or notes (dates as YYYY-MM-DD)
    GET    /api/text/<page>         {"blocks": {name: Markdown}, "titles": {page: {key: title}}}:
                                    the texts of <page>.html, each kept in text/<page>/<name>.md,
                                    and every page's renamed titles, kept in text/<page>/titles.json
    PUT    /text/<page>/<name>.md   save one of those texts; an empty body deletes it
    GET    /data/updated.json       {"updated": ..., "commit": ...}: when what the site shows last
                                    changed, the newest commit to site/ outside the Plan's files, as
                                    publish.py records it in the public snapshot
    PUT    /api/titles/<page>       {"key": ..., "title": ...}: rename a title of <page>.html (the
                                    key "title" is the page's own); an empty title restores it
    GET    /api/queue               {"revision": n, "lists": {"planned": [...], "active": [...]}}:
                                    the Plan page's runs not queued yet and in progress
    PUT    /api/queue               {"revision": n, "lists": ...}: replace both lists, refused (409)
                                    unless n is the saved revision; the reply gives the new one
    GET    /api/meetings            {"meetings": [{"date": ..., "title": ...}]}, newest first
    POST   /api/meetings            {"date": ..., "title": ...}: add a meeting, with an empty
                                    agenda and notes (the title, its name, is optional)
    PATCH  /api/meetings/<date>     {"title": ...} renames a meeting, {"date": ...} moves it
    DELETE /api/meetings/<date>     delete a meeting: its agenda, notes and name
    GET    /api/notes               {"notes": [{"id": ..., "title": ..., "edited": ...}]}: the Notes
                                    tab's notes, most recently edited first
    POST   /api/notes               {"title": ...}: add an empty note under that name
    PUT    /notes/<id>.md           save a note's text and record when; the reply is the note
    PATCH  /api/notes/<id>          {"title": ...} renames a note
    DELETE /api/notes/<id>          delete a note: its text and name
    POST   /api/media              an image body (PNG, JPEG, GIF, WebP): store it in media/, or with
                                    ?for=literature, ?for=meeting or ?for=notes in that tab's own
                                    media/ folder (literature/media/ and so on)
    PUT    /api/literature          {"order": [ids]}: reorder the resources (the page's order)
    POST   /api/literature          {"url": ..., "category": id}: add a resource, reading its title,
                                    authors and year (the category is optional)
    PATCH  /api/literature/<id>     {"seen": true or false} moves a resource between the two
                                    groups; {"title": ...} renames it; {"category": id or null}
                                    files it under a category, or under none
    DELETE /api/literature/<id>     remove a resource and its write-up
    GET    /api/categories          {"categories": [{"id": ..., "name": ...}]}: the Literature page's
                                    categories, in its order, kept in literature/categories.json
    POST   /api/categories          {"name": ...}: add a category, first in the order
    PUT    /api/categories          {"order": [ids]}: reorder the categories
    PATCH  /api/categories/<id>     {"name": ...}: rename a category; {"description": ...}: describe
                                    it in Markdown (an empty description removes it)
    DELETE /api/categories/<id>     delete a category; its resources stay, under no category

A meeting's name is kept in meeting/<date>.json; an unnamed meeting has none. A note's name, and
when its text was last saved, are kept in notes/<id>.json beside its text; the id comes from the
name the note was added with and stays when it is renamed.

The Literature, Meetings and Notes tabs are kept only in the checkout that holds their folders,
literature/, meeting/ and notes/, which git ignores because the repository is public. Where a folder
is missing, as on Kennel, that tab's page, files and API answer 404, and the pages are served
without its link.

Saving a document deletes the images in media/, and in the tabs' own media/ folders, that no
write-up, category description, agenda, notes, note, or page text link to, once they are more than a
day old (an image pasted into unsaved text is not linked yet).

    nohup setsid python3 site/serve.py --port 8765 > <log> 2>&1 < /dev/null &
"""
from __future__ import annotations

import argparse
from datetime import date, datetime
import functools
from html.parser import HTMLParser
import http.server
import io
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

SITE = Path(__file__).resolve().parent
LITERATURE = SITE / "literature"
LIST = LITERATURE / "papers.json"
CATEGORIES = LITERATURE / "categories.json"
CATEGORY_API = re.compile(r"/api/categories/([a-z0-9-]+)")
MEETINGS = SITE / "meeting"
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
MEETING_FILE = re.compile(r"(\d{4}-\d{2}-\d{2})-(?:agenda|notes)\.md")
MEETING_API = re.compile(r"/api/meetings/(\d{4}-\d{2}-\d{2})")
PARTS = ("agenda", "notes")
NOTES = SITE / "notes"
NOTE_ID = re.compile(r"[a-z0-9-]+")
NOTE_API = re.compile(r"/api/notes/([a-z0-9-]+)")
NOTE_FILE = re.compile(r"/notes/([a-z0-9-]+)\.md")
DOCUMENT = re.compile(r"/(literature/[A-Za-z0-9._-]+\.md|meeting/\d{4}-\d{2}-\d{2}-(?:agenda|notes)\.md)")
RESOURCE = re.compile(r"/api/literature/([A-Za-z0-9._-]+)")
ARXIV = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[a-z]{2})?/[0-9]{7})", re.I)
ATOM = {"a": "http://www.w3.org/2005/Atom"}
AGENT = "Mozilla/5.0 (functional-memory literature list)"
TEXT = SITE / "text"
TEXT_API = re.compile(r"/api/text/([a-z0-9-]+)")
TEXT_FILE = re.compile(r"/text/([a-z0-9-]+)/([a-z0-9-]+)\.md")
TITLES_API = re.compile(r"/api/titles/([a-z0-9-]+)")
TITLE_KEY = re.compile(r"[a-z0-9-]+")
MAX_TITLE = 200
QUEUE = SITE / "queue" / "runs.json"
QUEUE_LISTS = ("planned", "active")
QUEUE_ID = re.compile(r"[A-Za-z0-9_-]{1,40}")
MAX_QUEUE_TEXT = 500
MEDIA = SITE / "media"
IMAGES = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}
MAX_BYTES = 1 << 20
MAX_IMAGE_BYTES = 25 << 20
UNLINKED_IMAGE_SECONDS = 24 * 3600
MEDIA_LINK = re.compile(r"media/([A-Za-z0-9._-]+)")
# The local tabs, kept only in the checkout that holds their folders: each tab's folder, named like
# its page, and its API's addresses. Images pasted into a local tab are kept in media/ in its folder.
LOCAL_TABS = ((LITERATURE, ("/api/literature", "/api/categories")), (MEETINGS, ("/api/meetings",)),
              (NOTES, ("/api/notes",)))
MEDIA_FOLDERS = {"": MEDIA, **{folder.name: folder / "media" for folder, _ in LOCAL_TABS}}
FETCH_BYTES = 4 << 20
LOOPBACK = "0100007F"
PEERS = "/proc/net/tcp"
CHECK_PEERS = os.path.isfile(PEERS)
LOCK = threading.Lock()
MEDIA_LOCK = threading.Lock()


def peer_uid(client_port: int, server_port: int) -> int | None:
    """The Unix user owning the loopback TCP socket that connected to this server."""
    with open(PEERS) as table:
        next(table)
        for line in table:
            fields = line.split()
            if (fields[1] == f"{LOOPBACK}:{client_port:04X}"
                    and fields[2] == f"{LOOPBACK}:{server_port:04X}"):
                return int(fields[7])
    return None


def write_atomic(path: Path, content: str | bytes) -> None:
    data = content.encode("utf-8") if isinstance(content, str) else content
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=".", suffix=".tmp", delete=False) as handle:
        handle.write(data)
    os.chmod(handle.name, 0o644)
    os.replace(handle.name, path)


def prune_media() -> list[str]:
    """Delete images over a day old that no write-up, category description, agenda, notes, note, or
    page text link to, from media/ and the local tabs' media/ folders, and name them."""
    documents = [*LITERATURE.glob("*.md"), *LITERATURE.glob("categories.json"), *MEETINGS.glob("*.md"),
                 *NOTES.glob("*.md"), *TEXT.glob("*/*.md")]
    linked = {name for path in documents for name in MEDIA_LINK.findall(path.read_text(errors="replace"))}
    cutoff = time.time() - UNLINKED_IMAGE_SECONDS
    removed = []
    with MEDIA_LOCK:
        for folder in MEDIA_FOLDERS.values():
            for image in folder.glob("*") if folder.is_dir() else []:
                if (image.is_file() and not image.name.startswith(".") and image.name not in linked
                        and image.stat().st_mtime < cutoff):
                    image.unlink(missing_ok=True)
                    removed.append(image.relative_to(SITE).as_posix())
    return removed


def local_tab(route: str) -> Path | None:
    """The folder of the local tab whose page, files or API a request is for, if any."""
    for folder, apis in LOCAL_TABS:
        page = f"/{folder.name}"
        if (route in (f"{page}.html", f"{page}.js", *apis)
                or route.startswith((f"{page}/", *(f"{api}/" for api in apis)))):
            return folder
    return None


def load_titles() -> dict[str, dict[str, str]]:
    """The renamed titles of every page, by page and key."""
    return {path.parent.name: json.loads(path.read_text()) for path in sorted(TEXT.glob("*/titles.json"))}


def load_queue() -> dict:
    if QUEUE.is_file():
        return json.loads(QUEUE.read_text())
    return {"revision": 0, "lists": {name: [] for name in QUEUE_LISTS}}


def valid_queue(lists) -> bool:
    """Each list holds runs and groups of runs, every id unique: a run is {"id", "type": "run",
    "text"} and a group {"id", "type": "group", "name", "runs": [runs]}."""
    seen = set()

    def run(item) -> bool:
        return (isinstance(item, dict) and set(item) == {"id", "type", "text"} and item["type"] == "run"
                and isinstance(item["text"], str) and len(item["text"]) <= MAX_QUEUE_TEXT and identifier(item["id"]))

    def identifier(value) -> bool:
        if not isinstance(value, str) or not QUEUE_ID.fullmatch(value) or value in seen:
            return False
        seen.add(value)
        return True

    def entry(item) -> bool:
        if isinstance(item, dict) and item.get("type") == "group":
            return (set(item) == {"id", "type", "name", "runs"} and isinstance(item["name"], str)
                    and len(item["name"]) <= MAX_TITLE and identifier(item["id"]) and isinstance(item["runs"], list)
                    and all(run(member) for member in item["runs"]))
        return run(item)

    return (isinstance(lists, dict) and set(lists) == set(QUEUE_LISTS)
            and all(isinstance(lists[name], list) and all(entry(item) for item in lists[name]) for name in QUEUE_LISTS))


def meeting_files(day: str) -> list[Path]:
    """A meeting's agenda and notes, then the file with its name."""
    return [*(MEETINGS / f"{day}-{part}.md" for part in PARTS), MEETINGS / f"{day}.json"]


def meeting_exists(day: str) -> bool:
    return any(path.exists() for path in meeting_files(day)[:len(PARTS)])


def meeting(day: str) -> dict:
    try:
        title = json.loads((MEETINGS / f"{day}.json").read_text())["title"]
    except (OSError, ValueError, KeyError, TypeError):
        title = ""
    return {"date": day, "title": title if isinstance(title, str) else ""}


def list_meetings() -> list[dict]:
    """The meetings, newest first: a meeting is meeting/<date>-agenda.md and -notes.md."""
    names = (MEETING_FILE.fullmatch(path.name) for path in MEETINGS.glob("*.md"))
    return [meeting(day) for day in sorted({name.group(1) for name in names if name}, reverse=True)]


def save_title(day: str, title: str) -> None:
    path = MEETINGS / f"{day}.json"
    if title:
        write_atomic(path, json.dumps({"title": title}, ensure_ascii=False) + "\n")
    else:
        path.unlink(missing_ok=True)


def parse_day(value) -> str:
    """The value, if it is a real date written YYYY-MM-DD."""
    if not isinstance(value, str) or not DATE.fullmatch(value):
        raise ValueError(f"not a YYYY-MM-DD date: {value!r}")
    date.fromisoformat(value)
    return value


def parse_title(value) -> str:
    if not isinstance(value, str):
        raise ValueError("the name must be text")
    return " ".join(value.split())


def stamp(seconds: float | None = None) -> str:
    """Now, or a file's time, as local time with its UTC offset, to the second."""
    moment = datetime.now() if seconds is None else datetime.fromtimestamp(seconds)
    return moment.astimezone().isoformat(timespec="seconds")


def note(identifier: str) -> dict:
    """A note's id, name, and when its text was last saved. A note whose notes/<id>.json is missing
    is named by its id and dated by its text's file."""
    try:
        details = json.loads((NOTES / f"{identifier}.json").read_text())
        title, edited = details["title"], details["edited"]
        datetime.fromisoformat(edited)
        if not isinstance(title, str) or not title:
            raise ValueError(title)
    except (OSError, ValueError, KeyError, TypeError):
        title, edited = identifier, stamp((NOTES / f"{identifier}.md").stat().st_mtime)
    return {"id": identifier, "title": title, "edited": edited}


def list_notes() -> list[dict]:
    """The notes, most recently edited first: a note is notes/<id>.md."""
    notes = [note(path.stem) for path in NOTES.glob("*.md") if NOTE_ID.fullmatch(path.stem)]
    return sorted(notes, key=lambda item: (-datetime.fromisoformat(item["edited"]).timestamp(), item["title"].lower()))


def save_note(identifier: str, title: str, edited: str) -> None:
    content = json.dumps({"title": title, "edited": edited}, ensure_ascii=False) + "\n"
    write_atomic(NOTES / f"{identifier}.json", content)


def note_id(title: str) -> str:
    """A readable id from the name, unused by any note."""
    base = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40].strip("-") or "note"
    candidate, number = base, 2
    while (NOTES / f"{candidate}.md").exists() or (NOTES / f"{candidate}.json").exists():
        candidate, number = f"{base}-{number}", number + 1
    return candidate


def load_list() -> list[dict]:
    return json.loads(LIST.read_text()) if LIST.exists() else []


def save_list(papers: list[dict]) -> None:
    write_atomic(LIST, json.dumps(papers, indent=2, ensure_ascii=False) + "\n")


def load_categories() -> list[dict]:
    return json.loads(CATEGORIES.read_text()) if CATEGORIES.exists() else []


def save_categories(categories: list[dict]) -> None:
    write_atomic(CATEGORIES, json.dumps(categories, indent=2, ensure_ascii=False) + "\n")


def has_category(identifier: str) -> bool:
    return any(category["id"] == identifier for category in load_categories())


def category_id(name: str, categories: list[dict]) -> str:
    """A readable id from the name, unique among the categories."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40].strip("-") or "category"
    taken = {category["id"] for category in categories}
    candidate, number = base, 2
    while candidate in taken:
        candidate, number = f"{base}-{number}", number + 1
    return candidate


def parse_name(value) -> str:
    """A category's or a note's name: one line, not empty."""
    name = parse_title(value)
    if not name:
        raise ValueError("The name can't be empty")
    if len(name) > MAX_TITLE:
        raise ValueError(f"The name can be at most {MAX_TITLE} characters")
    return name


def fetch(url: str) -> tuple[bytes, str, str]:
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=20) as response:
        return (response.read(FETCH_BYTES), response.headers.get_content_type(),
                response.headers.get_content_charset() or "utf-8")


def arxiv_metadata(identifier: str) -> dict:
    data, _, _ = fetch(f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(identifier)}")
    entry = ET.fromstring(data).find("a:entry", ATOM)
    if entry is None or "api/errors" in entry.findtext("a:id", "", ATOM):
        raise ValueError(f"arXiv has no paper {identifier}")
    return {
        "title": " ".join(entry.findtext("a:title", "", ATOM).split()),
        "authors": [" ".join(author.findtext("a:name", "", ATOM).split())
                    for author in entry.findall("a:author", ATOM)],
        "year": int(entry.findtext("a:published", "", ATOM)[:4]),
        "source": "arXiv",
    }


class PageMetadata(HTMLParser):
    """Collects <meta> tags and the <title> of an HTML page."""

    def __init__(self):
        super().__init__()
        self.meta: dict[str, list[str]] = {}
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        key = (attrs.get("name") or attrs.get("property") or "").lower()
        if tag == "meta" and key and attrs.get("content"):
            self.meta.setdefault(key, []).append(" ".join(attrs["content"].split()))
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data


def author_name(name: str) -> str:
    """'Roy, Aurko' (citation metadata) becomes 'Aurko Roy'."""
    last, comma, first = name.partition(",")
    return f"{first.strip()} {last.strip()}" if comma and first.strip() and "," not in first else name


def link_metadata(url: str) -> dict:
    """Title, authors, year and site from a page's citation, Open Graph or <title> tags."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or url).removeprefix("www.")
    fallback = urllib.parse.unquote(parts.path.rstrip("/").rsplit("/", 1)[-1]) or host
    metadata = {"title": fallback, "authors": [], "year": None, "source": host}
    data, kind, charset = fetch(url)
    if kind not in ("text/html", "application/xhtml+xml"):
        return metadata
    page = PageMetadata()
    page.feed(data.decode(charset, "replace"))
    first = lambda *keys: next((page.meta[key][0] for key in keys if page.meta.get(key)), "")
    title = first("citation_title", "og:title", "twitter:title", "dc.title") or " ".join(page.title.split())
    published = first("citation_publication_date", "citation_date", "citation_online_date",
                      "article:published_time", "dc.date")
    year = re.search(r"(?:19|20)\d\d", published)
    authors = page.meta.get("citation_author") or page.meta.get("dc.creator") or []
    return {
        "title": title or fallback,
        "authors": [author_name(author) for author in authors],
        "year": int(year.group()) if year else None,
        "source": first("og:site_name") or host,
    }


def same_link(first: str, second: str) -> bool:
    normalize = lambda url: urllib.parse.urlsplit(url)._replace(scheme="", fragment="").geturl().rstrip("/")
    return normalize(first) == normalize(second)


def new_id(base: str, papers: list[dict]) -> str:
    base = re.sub(r"[^a-z0-9.]+", "-", base.lower()).strip("-.")
    if len(base) > 60:
        base = base[:61].rsplit("-", 1)[0]
    base = base.strip("-.") or "resource"
    taken = {paper["id"] for paper in papers}
    candidate, number = base, 2
    while candidate in taken or (LITERATURE / f"{candidate}.md").exists():
        candidate, number = f"{base}-{number}", number + 1
    return candidate


def updated() -> dict | None:
    """When what the site shows last changed: the newest commit to site/ outside the Plan's files."""
    result = subprocess.run(["git", "log", "-1", "--format=%cI%n%h", "--", "site", ":(exclude)site/text/queue",
                             ":(exclude)site/queue"], cwd=SITE.parent, capture_output=True, text=True)
    lines = result.stdout.split()
    return {"updated": lines[0], "commit": lines[1]} if result.returncode == 0 and len(lines) == 2 else None


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _same_user(self) -> bool:
        if not CHECK_PEERS or peer_uid(self.client_address[1], self.server.server_address[1]) == os.getuid():
            return True
        self.send_error(403)
        return False

    def _allowed(self) -> bool:
        """Answer only this server's own user, and nothing about a local tab this checkout lacks."""
        if not self._same_user():
            return False
        folder = local_tab(self._route())
        if folder is not None and not folder.is_dir():
            self.send_error(404)
            return False
        return True

    def send_head(self):
        """Serve the pages without the links to the local tabs this checkout lacks."""
        missing = [folder.name for folder, _ in LOCAL_TABS if not folder.is_dir()]
        path = Path(self.translate_path(self.path))
        if path.is_dir() and self._route().endswith("/"):
            path = path / "index.html"
        if not missing or path.suffix != ".html" or not path.is_file():
            return super().send_head()
        html = path.read_text(encoding="utf-8")
        for page in missing:
            html = re.sub(rf'^[ \t]*<a href="{page}\.html"[^>]*>[^<]*</a>[ \t]*\n', "", html, flags=re.M)
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return io.BytesIO(body)

    def _route(self) -> str:
        return urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)

    def _body(self) -> bytes | None:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BYTES:
            self.send_error(413)
            return None
        return self.rfile.read(length)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._allowed():
            return
        if self._route() == "/data/updated.json":
            stamp = updated()
            if stamp is None:
                self.send_error(404)
            else:
                self._json(200, stamp)
            return
        if self._route() == "/api/meetings":
            self._json(200, {"meetings": list_meetings()})
            return
        if self._route() == "/api/notes":
            self._json(200, {"notes": list_notes()})
            return
        if self._route() == "/api/queue":
            with LOCK:
                self._json(200, load_queue())
            return
        if self._route() == "/api/categories":
            with LOCK:
                self._json(200, {"categories": load_categories()})
            return
        page = TEXT_API.fullmatch(self._route())
        if page:
            if not (SITE / f"{page.group(1)}.html").is_file():
                self.send_error(404)
                return
            texts = sorted((TEXT / page.group(1)).glob("*.md"))
            self._json(200, {"blocks": {path.stem: path.read_text(errors="replace") for path in texts},
                             "titles": load_titles()})
            return
        super().do_GET()

    def do_HEAD(self):
        if self._allowed():
            super().do_HEAD()

    def do_PUT(self):
        if not self._allowed():
            return
        if self._route() == "/api/literature":
            self._reorder()
            return
        if self._route() == "/api/categories":
            self._reorder_categories()
            return
        titles = TITLES_API.fullmatch(self._route())
        if titles:
            self._rename_title(titles.group(1))
            return
        if self._route() == "/api/queue":
            self._save_queue()
            return
        if note_file := NOTE_FILE.fullmatch(self._route()):
            self._save_note(note_file.group(1))
            return
        match = DOCUMENT.fullmatch(self._route())
        block = TEXT_FILE.fullmatch(self._route())
        if match:
            target, found = SITE / match.group(1), (SITE / match.group(1)).is_file()
        elif block:  # a page's text, created on its first save
            target, found = TEXT / block.group(1) / f"{block.group(2)}.md", (SITE / f"{block.group(1)}.html").is_file()
        else:
            target, found = None, False
        if not found:
            self.send_error(404)
            return
        body = self._body()
        if body is None:
            return
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            self.send_error(400, "Documents must be UTF-8")
            return
        if block and not text.strip():
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(target, text)
        self.send_response(204)
        self.end_headers()
        for name in prune_media():
            print(f"removed unlinked image {name}", file=sys.stderr, flush=True)

    def _save_queue(self):
        body = self._body()
        if body is None:
            return
        try:
            change = json.loads(body)
            revision, lists = change["revision"], change["lists"]
        except (ValueError, KeyError, TypeError):
            revision = lists = None
        if not isinstance(revision, int) or not valid_queue(lists):
            self._json(400, {"error": "Expected {\"revision\": n, \"lists\": ...} with valid runs and groups"})
            return
        with LOCK:
            current = load_queue()["revision"]
            if revision != current:
                self._json(409, {"error": "The queue changed since the page loaded; reload it"})
                return
            QUEUE.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(QUEUE, json.dumps({"revision": current + 1, "lists": lists}, indent=2, ensure_ascii=False) + "\n")
        self._json(200, {"revision": current + 1})

    def _rename_title(self, page: str):
        if not (SITE / f"{page}.html").is_file():
            self.send_error(404)
            return
        body = self._body()
        if body is None:
            return
        try:
            change = json.loads(body)
            key, title = change["key"], " ".join(change["title"].split())
        except (ValueError, KeyError, TypeError, AttributeError):
            key = title = None
        if not isinstance(key, str) or not TITLE_KEY.fullmatch(key) or title is None or len(title) > MAX_TITLE:
            self._json(400, {"error": f'Expected {{"key": ..., "title": ...}}, a title of at most {MAX_TITLE} characters'})
            return
        target = TEXT / page / "titles.json"
        with LOCK:
            titles = json.loads(target.read_text()) if target.is_file() else {}
            if title:
                titles[key] = title
            else:
                titles.pop(key, None)
            if titles:
                target.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(target, json.dumps(titles, indent=2, ensure_ascii=False) + "\n")
            else:
                target.unlink(missing_ok=True)
        self._json(200, {"titles": titles})

    def _reorder(self):
        body = self._body()
        if body is None:
            return
        try:
            order = json.loads(body)["order"]
        except (ValueError, KeyError, TypeError):
            order = None
        if not isinstance(order, list) or not all(isinstance(identifier, str) for identifier in order):
            self._json(400, {"error": 'Expected {"order": [ids]}'})
            return
        with LOCK:
            papers = {paper["id"]: paper for paper in load_list()}
            if len(order) != len(papers) or set(order) != set(papers):
                self._json(409, {"error": "The list changed since the page loaded; reload it"})
                return
            save_list([papers[identifier] for identifier in order])
        self._json(200, {"order": order})

    def _reorder_categories(self):
        body = self._body()
        if body is None:
            return
        try:
            order = json.loads(body)["order"]
        except (ValueError, KeyError, TypeError):
            order = None
        if not isinstance(order, list) or not all(isinstance(identifier, str) for identifier in order):
            self._json(400, {"error": 'Expected {"order": [ids]}'})
            return
        with LOCK:
            categories = {category["id"]: category for category in load_categories()}
            if len(order) != len(categories) or set(order) != set(categories):
                self._json(409, {"error": "The categories changed since the page loaded; reload it"})
                return
            save_categories([categories[identifier] for identifier in order])
        self._json(200, {"order": order})

    def _name(self, key: str = "name") -> str | None:
        """The name in a {key: ...} body, or None once an error is sent."""
        body = self._body()
        if body is None:
            return None
        try:
            value = json.loads(body)[key]
        except (ValueError, KeyError, TypeError):
            self._json(400, {"error": f'Expected {{"{key}": ...}}'})
            return None
        try:
            return parse_name(value)
        except ValueError as error:
            self._json(400, {"error": str(error)})
            return None

    def _add_category(self):
        name = self._name()
        if name is None:
            return
        with LOCK:
            categories = load_categories()
            category = {"id": category_id(name, categories), "name": name}
            save_categories([category, *categories])
        self._json(201, category)

    def _change_category(self, identifier: str):
        """Rename a category, or describe it: a description is Markdown, removed when emptied."""
        body = self._body()
        if body is None:
            return
        try:
            changes = json.loads(body)
        except ValueError:
            changes = None
        if not isinstance(changes, dict) or not changes or set(changes) - {"name", "description"}:
            self._json(400, {"error": 'Expected {"name": ...} or {"description": ...}'})
            return
        try:
            name = parse_name(changes["name"]) if "name" in changes else None
            if not isinstance(changes.get("description", ""), str):
                raise ValueError("The description must be text")
        except ValueError as error:
            self._json(400, {"error": str(error)})
            return
        with LOCK:
            categories = load_categories()
            category = next((other for other in categories if other["id"] == identifier), None)
            if category is None:
                self._json(404, {"error": f"No category {identifier}"})
                return
            if name is not None:
                category["name"] = name
            if "description" in changes:
                category.pop("description", None)
                if changes["description"].strip():
                    category["description"] = changes["description"].strip()
            save_categories(categories)
        self._json(200, category)

    def _delete_category(self, identifier: str):
        with LOCK:
            categories = load_categories()
            if not any(category["id"] == identifier for category in categories):
                self._json(404, {"error": f"No category {identifier}"})
                return
            save_categories([category for category in categories if category["id"] != identifier])
            papers = load_list()
            filed = [paper for paper in papers if paper.get("category") == identifier]
            for paper in filed:
                del paper["category"]
            if filed:
                save_list(papers)
        self.send_response(204)
        self.end_headers()

    def _delete_resource(self, identifier: str):
        with LOCK:
            papers = load_list()
            if not any(paper["id"] == identifier for paper in papers):
                self._json(404, {"error": f"No resource {identifier}"})
                return
            save_list([paper for paper in papers if paper["id"] != identifier])
            (LITERATURE / f"{identifier}.md").unlink(missing_ok=True)
        self.send_response(204)
        self.end_headers()

    def _upload(self):
        tab = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("for", [""])[0]
        folder = MEDIA_FOLDERS.get(tab)
        if folder is None:
            self._json(400, {"error": f"No tab {tab} keeps its own images"})
            return
        if tab and not folder.parent.is_dir():
            self.send_error(404)
            return
        kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        length = int(self.headers.get("Content-Length") or 0)
        if kind not in IMAGES:
            self._json(415, {"error": "Only PNG, JPEG, GIF and WebP images can be added"})
            return
        if not 0 < length <= MAX_IMAGE_BYTES:
            self._json(413, {"error": f"Images must be at most {MAX_IMAGE_BYTES >> 20} MB"})
            return
        data = self.rfile.read(length)
        folder.mkdir(exist_ok=True)
        name = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}{IMAGES[kind]}"
        write_atomic(folder / name, data)
        self._json(201, {"path": (folder / name).relative_to(SITE).as_posix()})

    def _add_meeting(self):
        body = self._body()
        if body is None:
            return
        try:
            request = json.loads(body)
            day = parse_day(request["date"])
            title = parse_title(request.get("title", ""))
        except (ValueError, KeyError, TypeError, AttributeError):
            self._json(400, {"error": 'Expected {"date": "YYYY-MM-DD", "title": ...}'})
            return
        with LOCK:
            if meeting_exists(day):  # a meeting already on that date stays as it is
                self._json(200, meeting(day))
                return
            MEETINGS.mkdir(exist_ok=True)
            for path in meeting_files(day)[:len(PARTS)]:
                path.touch()
            save_title(day, title)
        self._json(201, meeting(day))

    def _change_meeting(self, day: str):
        body = self._body()
        if body is None:
            return
        try:
            changes = json.loads(body)
            if not isinstance(changes, dict) or not changes or set(changes) - {"date", "title"}:
                raise ValueError(changes)
            moved = parse_day(changes.get("date", day))
            title = parse_title(changes["title"]) if "title" in changes else None
        except (ValueError, TypeError):
            self._json(400, {"error": 'Expected {"date": "YYYY-MM-DD"} or {"title": ...}'})
            return
        with LOCK:
            if not meeting_exists(day):
                self._json(404, {"error": f"No meeting on {day}"})
                return
            if moved != day:
                if meeting_exists(moved):
                    self._json(409, {"error": f"There is already a meeting on {moved}"})
                    return
                for old, new in zip(meeting_files(day), meeting_files(moved)):
                    if old.exists():
                        os.rename(old, new)
            if title is not None:
                save_title(moved, title)
        self._json(200, meeting(moved))

    def _add_note(self):
        title = self._name("title")
        if title is None:
            return
        with LOCK:
            identifier = note_id(title)
            NOTES.mkdir(exist_ok=True)
            (NOTES / f"{identifier}.md").touch()
            save_note(identifier, title, stamp())
        self._json(201, note(identifier))

    def _rename_note(self, identifier: str):
        title = self._name("title")
        if title is None:
            return
        with LOCK:
            if not (NOTES / f"{identifier}.md").is_file():
                self._json(404, {"error": f"No note {identifier}"})
                return
            save_note(identifier, title, note(identifier)["edited"])
        self._json(200, note(identifier))

    def _save_note(self, identifier: str):
        """Save a note's text, recording when; an emptied note stays, empty."""
        body = self._body()
        if body is None:
            return
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            self.send_error(400, "Documents must be UTF-8")
            return
        path = NOTES / f"{identifier}.md"
        with LOCK:
            if not path.is_file():
                self._json(404, {"error": f"No note {identifier}"})
                return
            write_atomic(path, text)
            save_note(identifier, note(identifier)["title"], stamp())
        self._json(200, note(identifier))
        for name in prune_media():
            print(f"removed unlinked image {name}", file=sys.stderr, flush=True)

    def _delete_note(self, identifier: str):
        with LOCK:
            if not (NOTES / f"{identifier}.md").is_file():
                self._json(404, {"error": f"No note {identifier}"})
                return
            (NOTES / f"{identifier}.md").unlink()
            (NOTES / f"{identifier}.json").unlink(missing_ok=True)
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        if not self._allowed():
            return
        if self._route() == "/api/media":
            self._upload()
            return
        if self._route() == "/api/meetings":
            self._add_meeting()
            return
        if self._route() == "/api/notes":
            self._add_note()
            return
        if self._route() == "/api/categories":
            self._add_category()
            return
        if self._route() != "/api/literature":
            self.send_error(404)
            return
        body = self._body()
        if body is None:
            return
        try:
            request = json.loads(body)
            url, category = request["url"].strip(), request.get("category")
        except (ValueError, KeyError, TypeError, AttributeError):
            self._json(400, {"error": 'Expected {"url": ...}'})
            return
        if category is not None and (not isinstance(category, str) or not has_category(category)):
            self._json(404, {"error": "That category no longer exists; reload the page"})
            return
        if urllib.parse.urlsplit(url).scheme not in ("http", "https") or not urllib.parse.urlsplit(url).hostname:
            self._json(400, {"error": "The link must be an http or https address"})
            return
        if re.search(r"\s", url):  # several links in one, which the page now sends one at a time
            self._json(400, {"error": "Expected one link; reload the page to add several at once"})
            return
        arxiv = ARXIV.search(url)
        identifier = arxiv.group(1) if arxiv else None
        try:
            try:
                metadata = arxiv_metadata(identifier) if identifier else link_metadata(url)
            except Exception:
                if not identifier:
                    raise
                metadata = link_metadata(f"https://arxiv.org/abs/{identifier}") | {"source": "arXiv"}
        except Exception as error:
            self._json(502, {"error": f"Could not read the link: {error}"})
            return
        with LOCK:
            papers = load_list()
            for paper in papers:
                if (identifier and paper.get("arxiv") == identifier) or same_link(paper["url"], url):
                    self._json(409, {"error": f"Already listed: {paper['title']}"})
                    return
            if category is not None and not has_category(category):
                self._json(404, {"error": "That category no longer exists; reload the page"})
                return
            entry = {"id": new_id(identifier or metadata["title"], papers), **metadata, "url": url,
                     **({"arxiv": identifier} if identifier else {}), "seen": False,
                     **({"category": category} if category else {}), "added": date.today().isoformat()}
            (LITERATURE / f"{entry['id']}.md").touch()
            save_list([entry, *papers])
        self._json(201, entry)

    def do_DELETE(self):
        if not self._allowed():
            return
        if category := CATEGORY_API.fullmatch(self._route()):
            self._delete_category(category.group(1))
            return
        if resource := RESOURCE.fullmatch(self._route()):
            self._delete_resource(resource.group(1))
            return
        if note_match := NOTE_API.fullmatch(self._route()):
            self._delete_note(note_match.group(1))
            return
        match = MEETING_API.fullmatch(self._route())
        if not match:
            self.send_error(404)
            return
        with LOCK:
            if not meeting_exists(match.group(1)):
                self._json(404, {"error": f"No meeting on {match.group(1)}"})
                return
            for path in meeting_files(match.group(1)):
                path.unlink(missing_ok=True)
        self.send_response(204)
        self.end_headers()

    def do_PATCH(self):
        if not self._allowed():
            return
        if meeting_match := MEETING_API.fullmatch(self._route()):
            self._change_meeting(meeting_match.group(1))
            return
        if note_match := NOTE_API.fullmatch(self._route()):
            self._rename_note(note_match.group(1))
            return
        if category_match := CATEGORY_API.fullmatch(self._route()):
            self._change_category(category_match.group(1))
            return
        match = RESOURCE.fullmatch(self._route())
        if not match:
            self.send_error(404)
            return
        body = self._body()
        if body is None:
            return
        try:
            changes = json.loads(body)
        except ValueError:
            changes = None
        if not isinstance(changes, dict) or not changes or set(changes) - {"seen", "title", "category"}:
            self._json(400, {"error": 'Expected {"seen": true or false}, {"title": ...} or {"category": id or null}'})
            return
        if "category" in changes and changes["category"] is not None and not isinstance(changes["category"], str):
            self._json(400, {"error": "category must be a category's id or null"})
            return
        if "seen" in changes and not isinstance(changes["seen"], bool):
            self._json(400, {"error": "seen must be true or false"})
            return
        if "title" in changes:
            title = " ".join(changes["title"].split()) if isinstance(changes["title"], str) else ""
            if not title:
                self._json(400, {"error": "The title can't be empty"})
                return
            changes["title"] = title
        with LOCK:
            papers = load_list()
            entry = next((paper for paper in papers if paper["id"] == match.group(1)), None)
            if entry is None:
                self._json(404, {"error": f"No resource {match.group(1)}"})
                return
            category = changes.pop("category", entry.get("category"))
            if category is not None and category != entry.get("category") and not has_category(category):
                self._json(404, {"error": "That category no longer exists; reload the page"})
                return
            entry.update(changes)
            if category is None:
                entry.pop("category", None)
            else:
                entry["category"] = category
            save_list(papers)
        self._json(200, entry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    handler = functools.partial(Handler, directory=str(SITE))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        if not CHECK_PEERS:
            print("No /proc/net/tcp here: answering every local connection", file=sys.stderr, flush=True)
        print(f"Serving http://127.0.0.1:{args.port}", file=sys.stderr, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
