"""Recover a navigation tree from corpora that already carry structure.

DecisionRAG needs a tree, but many corpora already have one: URL/folder paths
and metadata above the document, HTML or Markdown headings inside it, or, as a
last resort, a heading-like plain-text layout. This module turns those signals
into `tree.Node` hierarchies (folder -> document -> section -> passage) without
clustering or model calls, and gives every internal node a description that
names what it holds, so the decision model can judge it.

Every node records how its structure was recovered in
`payload["structure_source"]`: `path`, `html`, `markdown`, `layout` (a
plain-text heuristic, the most fragile) or `none`. `structure_report` counts
them so a fragile build is visible before it is used.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

from tree import Node, walk

ROOT_ID = "__root__"
MAX_PASSAGE_CHARS = 700
MIN_PASSAGE_CHARS = 120
MAX_COVERED = 12
SUMMARY_CHARS = 160
TEXT_SUFFIXES = {".md": "markdown", ".markdown": "markdown", ".html": "html", ".htm": "html",
                 ".txt": "text"}


@dataclass
class Section:
    title: str
    level: int
    paragraphs: list[str] = field(default_factory=list)
    children: list[Section] = field(default_factory=list)
    source: str = "none"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _nest(headed: Iterable[tuple[int, str, list[str]]], title: str, source: str,
          lead: list[str]) -> Section:
    """Build a section tree from (level, heading, paragraphs) in document order."""
    root = Section(title, 0, list(lead), source=source)
    stack = [root]
    for level, heading, paragraphs in headed:
        while len(stack) > 1 and stack[-1].level >= level:
            stack.pop()
        section = Section(heading, level, list(paragraphs), source=source)
        stack[-1].children.append(section)
        stack.append(section)
    return root


# ---------- parsers: text -> Section ----------

_ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def parse_markdown(text: str, title: str = "") -> Section:
    lines = text.splitlines()
    blocks: list[tuple[int, str, list[str]]] = []
    lead: list[str] = []
    current: list[str] = lead
    paragraph: list[str] = []
    in_fence = False

    def flush():
        if paragraph:
            current.append(_clean(" ".join(paragraph)))
            paragraph.clear()

    for i, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
            paragraph.append(line.strip("`~ "))
            continue
        if in_fence:
            paragraph.append(line)
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        atx = _ATX.match(line)
        if atx or (line.strip() and not paragraph and re.fullmatch(r"\s*(=+|-+)\s*", nxt)
                   and not re.fullmatch(r"\s*-+\s*", line)):
            flush()
            if atx:
                level, heading = len(atx.group(1)), atx.group(2)
            else:
                level, heading = (1 if nxt.strip().startswith("=") else 2), line
            blocks.append((level, _clean(heading), []))
            current = blocks[-1][2]
        elif re.fullmatch(r"\s*(=+|-+)\s*", line) and blocks and not paragraph \
                and blocks[-1][1] == _clean(lines[i - 1]):
            continue  # setext underline already consumed
        elif not line.strip():
            flush()
        elif re.match(r"\s*([-*+]|\d+[.)])\s+", line):
            flush()
            paragraph.append(line.strip())
        else:
            paragraph.append(line.strip())
    flush()
    if not title:
        top = next((h for lvl, h, _ in blocks if lvl == 1), None)
        title = top or ""
        if top and sum(lvl == 1 for lvl, _, _ in blocks) == 1:
            # A single H1 is the document title, not a section.
            index = next(i for i, b in enumerate(blocks) if b[0] == 1)
            lead = lead + blocks[index][2]
            blocks = blocks[:index] + blocks[index + 1:]
    return _nest(blocks, title, "markdown", lead)


class _HtmlCollector(HTMLParser):
    SKIP = {"script", "style", "nav", "header", "footer", "aside", "noscript", "template",
            "svg", "form"}
    BLOCK = {"p", "li", "td", "th", "pre", "blockquote", "dd", "dt", "figcaption", "div",
             "section", "article", "tr", "br", "table", "ul", "ol", "main", "caption"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.blocks: list[tuple[int, str, list[str]]] = []
        self.lead: list[str] = []
        self._skip = 0
        self._heading: int | None = None
        self._in_title = False
        self._buffer: list[str] = []

    def _target(self) -> list[str]:
        return self.blocks[-1][2] if self.blocks else self.lead

    def _flush(self):
        text = _clean("".join(self._buffer))
        self._buffer.clear()
        if not text:
            return
        if self._heading is not None:
            self.blocks.append((self._heading, text, []))
        else:
            self._target().append(text)

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif self._skip:
            return
        elif tag == "title":
            self._in_title = True
        elif re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self._heading = int(tag[1])
        elif tag in self.BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif self._skip:
            return
        elif tag == "title":
            self._in_title = False
        elif re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self._heading = None
        elif tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self._buffer.append(data)


def parse_html(text: str, title: str = "") -> Section:
    collector = _HtmlCollector()
    collector.feed(text)
    collector.close()
    collector._flush()
    blocks, lead = collector.blocks, collector.lead
    title = title or _clean(collector.title)
    h1 = [i for i, b in enumerate(blocks) if b[0] == 1]
    if len(h1) == 1:  # the page's single H1 is its title
        title = title or blocks[h1[0]][1]
        lead = lead + blocks[h1[0]][2]
        blocks = blocks[:h1[0]] + blocks[h1[0] + 1:]
    return _nest(blocks, title, "html", lead)


_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+(\S.*)$")
_TERMINAL = re.compile(r"[.!?;,]$")


def _layout_heading(line: str, prev_blank: bool, next_blank: bool) -> tuple[int, str] | None:
    """Heuristic heading detection for plain text; returns (level, heading) or None."""
    s = line.strip()
    if not s or len(s) > 80 or len(s.split()) > 12 or _TERMINAL.search(s):
        return None
    numbered = _NUMBERED.match(s)
    if numbered and prev_blank:
        return numbered.group(1).count(".") + 1, s
    letters = [c for c in s if c.isalpha()]
    if prev_blank and next_blank and letters:
        if all(c.isupper() for c in letters) and len(letters) > 1:
            return 1, s
        if s.endswith(":") or s[0].isupper():
            return 2, s.rstrip(":")
    return None


def parse_plain_text(text: str, title: str = "") -> Section:
    lines = text.splitlines()
    blocks: list[tuple[int, str, list[str]]] = []
    lead: list[str] = []
    paragraph: list[str] = []

    def flush():
        if paragraph:
            (blocks[-1][2] if blocks else lead).append(_clean(" ".join(paragraph)))
            paragraph.clear()

    for i, line in enumerate(lines):
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
        # A heading must be followed by body text somewhere, not end the file.
        has_body = any(x.strip() for x in lines[i + 1:])
        heading = _layout_heading(line, prev_blank, next_blank) if has_body else None
        if heading:
            flush()
            blocks.append((heading[0], heading[1], []))
        elif not line.strip():
            flush()
        else:
            paragraph.append(line.strip())
    flush()
    if not title and blocks and not lead and lines and lines[0].strip() == blocks[0][1]:
        # A heading on the very first line is the document's title.
        title, lead, blocks = blocks[0][1], blocks[0][2], blocks[1:]
    return _nest(blocks, title, "layout" if blocks else "none", lead)


PARSERS = {"markdown": parse_markdown, "html": parse_html, "text": parse_plain_text}


# ---------- passages and descriptions ----------

_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+")


def chunk_paragraphs(paragraphs: Sequence[str], max_chars: int = MAX_PASSAGE_CHARS,
                     min_chars: int = MIN_PASSAGE_CHARS) -> list[str]:
    """Merge short paragraphs and split long ones at sentence boundaries."""
    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        current = ""
        for sentence in _SENTENCE.split(paragraph):
            while len(sentence) > max_chars:  # one enormous sentence: hard split
                if current:
                    pieces.append(current)
                    current = ""
                pieces.append(sentence[:max_chars])
                sentence = sentence[max_chars:]
            if current and len(current) + 1 + len(sentence) > max_chars:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)
    merged: list[str] = []
    for piece in pieces:
        if merged and (len(merged[-1]) < min_chars or len(piece) < min_chars) \
                and len(merged[-1]) + 1 + len(piece) <= max_chars:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return merged


def _summary(paragraphs: Sequence[str]) -> str:
    if not paragraphs:
        return ""
    first = _SENTENCE.split(paragraphs[0], maxsplit=1)[0]
    return first if len(first) <= SUMMARY_CHARS else first[:SUMMARY_CHARS].rsplit(" ", 1)[0] + "..."


def _covers(labels: Sequence[str]) -> str:
    shown = list(labels[:MAX_COVERED])
    if len(labels) > MAX_COVERED:
        shown.append(f"... ({len(labels) - MAX_COVERED} more)")
    return ", ".join(shown)


def _describe(path: Sequence[str], paragraphs: Sequence[str], child_labels: Sequence[str]) -> str:
    text = " > ".join(p for p in path if p) or "Untitled"
    summary = _summary(paragraphs)
    if summary:
        text += f": {summary}"
    if child_labels:
        text += f"; covers: {_covers(child_labels)}"
    return text


def _collapse(section: Section) -> Section:
    """Drop empty sections and fold heading-only wrappers into their single child."""
    section.children = [c for c in (_collapse(c) for c in section.children)
                        if c.paragraphs or c.children]
    if section.level and not section.paragraphs and len(section.children) == 1:
        only = section.children[0]
        return Section(f"{section.title} > {only.title}", section.level, only.paragraphs,
                       only.children, section.source)
    return section


def document_node(node_id: str, title: str, section: Section, *, path: Sequence[str] = (),
                  max_chars: int = MAX_PASSAGE_CHARS, min_chars: int = MIN_PASSAGE_CHARS) -> Node:
    section = _collapse(section)
    title = title or section.title or "Untitled document"
    first = section.children[0] if section.children else None
    if first and not section.paragraphs and first.title.casefold() == title.casefold():
        # The body repeats the title as its first heading: treat it as the title.
        section = Section(section.title, 0, first.paragraphs,
                          first.children + section.children[1:], section.source)

    def build(sec: Section, sec_id: str, trail: list[str], kind: str) -> Node:
        passages = chunk_paragraphs(sec.paragraphs, max_chars, min_chars)
        leaves = [Node(f"{sec_id}/p{i}", f"{' > '.join(trail)}: {text}",
                       payload={"kind": "passage", "text": text, "title_path": tuple(trail),
                                "structure_source": sec.source})
                  for i, text in enumerate(passages)]
        subs = [build(c, f"{sec_id}/s{j}", trail + [c.title], "section")
                for j, c in enumerate(sec.children)]
        if kind == "section" and len(leaves) == 1 and not subs:
            # A one-passage section would cost a judgment for nothing: it is the passage.
            only = leaves[0]
            return Node(sec_id, only.description, payload=only.payload)
        description = _describe(trail, sec.paragraphs, [c.title for c in sec.children])
        return Node(sec_id, description, tuple(leaves + subs),
                    {"kind": kind, "title_path": tuple(trail), "structure_source": sec.source,
                     "path": tuple(path)})

    return build(section, node_id, [title], "document")


# ---------- above the document: paths and metadata ----------

def path_segments(location: str | None) -> list[str]:
    """Folder segments of a URL, file path or metadata path; the last segment is the item."""
    if not location:
        return []
    parsed = urlparse(location)
    raw = parsed.path if parsed.scheme and parsed.netloc else location
    parts = [unquote(p) for p in PurePosixPath(raw.replace("\\", "/")).parts if p not in ("/", "")]
    folders = parts[:-1]
    if parsed.scheme and parsed.netloc:
        folders = [parsed.netloc, *folders]
    return [re.sub(r"[-_]+", " ", p) for p in folders]


def build_corpus_tree(documents: Sequence[dict], **chunking) -> Node:
    """documents: dicts with title, text, format (markdown|html|text) and optional path.

    `path` (URL, file path or a/b/c metadata) supplies the hierarchy above the
    document. Single-child folder chains are merged so no level wastes a judgment.
    """
    trie: dict = {"folders": {}, "docs": []}
    for index, doc in enumerate(documents):
        fmt = doc.get("format", "text")
        if fmt not in PARSERS:
            raise ValueError(f"unknown document format {fmt!r}")
        section = PARSERS[fmt](doc.get("text", ""), doc.get("title", ""))
        segments = list(doc.get("segments") or path_segments(doc.get("path")))
        node = document_node(f"d{index}", doc.get("title") or section.title or doc.get("name", ""),
                             section, path=segments, **chunking)
        if not node.children:
            continue  # nothing to retrieve
        branch = trie
        for segment in segments:
            branch = branch["folders"].setdefault(segment, {"folders": {}, "docs": []})
        branch["docs"].append(node)

    counter = iter(range(1_000_000))

    def fold(name: str, branch: dict, trail: list[str]) -> list[Node]:
        while len(branch["folders"]) == 1 and not branch["docs"]:
            (child_name, child), = branch["folders"].items()
            if name:  # merge a single-child chain into one folder
                name = f"{name}/{child_name}"
                trail = trail[:-1] + [name]
            # at the root, a prefix every document shares (e.g. one host) carries no signal
            branch = child
        children: list[Node] = []
        for child_name, child in branch["folders"].items():
            children += fold(child_name, child, trail + [child_name])
        children += branch["docs"]
        if not name:
            return children
        labels = [c.payload.get("title_path", (c.description,))[0] if c.payload.get("kind") == "document"
                  else c.payload.get("folder", c.id) for c in children]
        description = f"Folder {' > '.join(trail)}; covers: {_covers(labels)}"
        return [Node(f"f{next(counter)}", description, tuple(children),
                     {"kind": "folder", "folder": " > ".join(trail), "structure_source": "path"})]

    return Node(ROOT_ID, "corpus", tuple(fold("", trie, [])))


def _file_title(path: Path) -> str:
    return re.sub(r"[-_]+", " ", path.stem).strip()


def load_documents(paths: Iterable[Path]) -> list[dict]:
    """Read .md/.html/.txt files (directories recursively) and JSON document lists.

    For a directory, each file's relative folder becomes its path, so the
    directory layout supplies the hierarchy above the document.
    """
    documents: list[dict] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for file in sorted(p for p in path.rglob("*") if p.suffix.lower() in TEXT_SUFFIXES):
                documents.append({"title": "", "format": TEXT_SUFFIXES[file.suffix.lower()],
                                  "text": file.read_text(encoding="utf-8", errors="replace"),
                                  "path": file.relative_to(path).as_posix(),
                                  "name": _file_title(file)})
        elif path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            for doc in data["documents"] if isinstance(data, dict) else data:
                if "passages" in doc and "text" not in doc:  # the demo's pre-chunked format
                    doc = {**doc, "format": "markdown",
                           "text": "\n\n".join(p["text"] for p in doc["passages"])}
                documents.append(doc)
        elif path.suffix.lower() in TEXT_SUFFIXES:
            documents.append({"title": "", "format": TEXT_SUFFIXES[path.suffix.lower()],
                              "text": path.read_text(encoding="utf-8", errors="replace"),
                              "name": _file_title(path)})
        else:
            raise ValueError(f"unsupported corpus file: {path}")
    return documents


def structure_report(root: Node) -> dict:
    """Counts by node kind and structure source, plus mechanical warnings."""
    kinds: dict[str, int] = {}
    sources: dict[str, int] = {}
    warnings = []
    max_depth, max_children = 0, 0
    pending = [(root, 0)]
    while pending:
        node, depth = pending.pop()
        max_depth = max(max_depth, depth)
        max_children = max(max_children, len(node.children))
        pending += [(c, depth + 1) for c in node.children]
        if node is root:
            continue
        kind = node.payload.get("kind", "unknown")
        kinds[kind] = kinds.get(kind, 0) + 1
        if kind != "passage":
            source = node.payload.get("structure_source", "none")
            sources[source] = sources.get(source, 0) + 1
        if kind == "document" and all(c.payload.get("kind") == "passage" for c in node.children) \
                and len(node.children) > 20:
            warnings.append({"node_id": node.id, "code": "flat_long_document",
                             "detail": f"{len(node.children)} passages and no recovered sections"})
    if sources.get("layout"):
        warnings.append({"node_id": None, "code": "layout_headings",
                         "detail": f"{sources['layout']} nodes rely on plain-text heading "
                                   "heuristics; inspect them before trusting navigation"})
    return {"kinds": kinds, "structure_sources": sources, "max_depth": max_depth,
            "max_children": max_children, "warnings": warnings}


def passage_text(root: Node) -> dict[str, tuple[str, str]]:
    """id -> (title path, text) for every passage leaf."""
    return {n.id: (" > ".join(n.payload.get("title_path", ())), n.payload.get("text", n.description))
            for n in walk(root) if n.payload.get("kind") == "passage"}
